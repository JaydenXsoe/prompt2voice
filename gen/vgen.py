#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kokoro-82M voice generator with timestamp-aware silence padding.

Features
- Auto-downloads hexgrad/Kokoro-82M with huggingface_hub (or uses an existing local dir)
- Reads a script file that may optionally contain timestamps like:
    [00:00] Hello there
    [00:04] Not too bad...
    [00:13] ummmmm
  and pads inter-line silence so each line begins at its target time.
- If the script has NO timestamps, lines are generated back-to-back.
- Saves a single stitched WAV and (optionally) per-line WAVs.

Usage
  python gen/vgen.py \
      --script data/example.txt \
      --out out.wav \
      --voice af_heart \
      --lang a \
      --speed 1.0 \
      --model-dir ~/.cache/kokoro-82M  # optional; will be created/fetched

Notes
- Sample rate is 24 kHz per Kokoro defaults.
- On Apple Silicon, you can enable MPS fallback: 
    PYTORCH_ENABLE_MPS_FALLBACK=1 python gen/vgen.py ...
"""
from __future__ import annotations
import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple, Sequence, Dict

import numpy as np
import soundfile as sf
import torch
import librosa

# Use the shared Ollama chat helper
from gen.model import ollama_response

# huggingface_hub is preferred over shelling out to `huggingface-cli`.
# It will share the same cache under HF_HOME/HF_HUB_CACHE if set.
from huggingface_hub import snapshot_download

try:
    from kokoro import KPipeline
except Exception:
    KPipeline = None  # Will error if used without availability

try:
    from TTS.api import TTS as CoquiTTS
except Exception:
    CoquiTTS = None

PYTORCH_ENABLE_MPS_FALLBACK=1

SR = 24000  # internal working SR; we resample other engines to 24k for consistency
TIMESTAMP_RE = re.compile(r"^\s*\[(?P<h>\d{1,2}:)?(?P<m>\d{1,2}):(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?\]\s*(?P<text>.*)$")
# Generic tag parser after timestamp: [key=value]
TAG_RE = re.compile(r"^\s*\[(?P<key>\w+?)=(?P<val>[^\]]+)\]\s*(?P<rest>.*)$")

@dataclass
class Line:
    start_s: Optional[float]  # None if no timestamp present
    text: str
    voice: Optional[str] = None  # optional per-line voice override
    speed: Optional[float] = None  # optional per-line speed override
    pause: Optional[float] = None  # optional extra trailing silence in seconds


def parse_script(path: str) -> List[Line]:
    lines: List[Line] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f.read().splitlines():
            if not raw.strip():
                continue
            ts = None
            text = raw
            m = TIMESTAMP_RE.match(raw)
            if m:
                h = m.group("h")
                mnt = int(m.group("m"))
                sec = int(m.group("s"))
                ms = m.group("ms")
                hours = int(h[:-1]) if h else 0
                total = hours * 3600 + mnt * 60 + sec
                if ms:
                    total += int(ms) / (1000 if len(ms) == 3 else (10 ** len(ms)))
                ts = total
                text = m.group("text").strip()

            # Parse any leading [key=value] tags (voice, speed, etc.)
            tags: Dict[str, str] = {}
            while True:
                tm = TAG_RE.match(text)
                if not tm:
                    break
                key = tm.group("key").strip().lower()
                val = tm.group("val").strip()
                tags[key] = val
                text = tm.group("rest").strip()

            voice = tags.get("voice")
            speed_val: Optional[float] = None
            if "speed" in tags:
                try:
                    speed_val = float(tags["speed"])  # type: ignore[arg-type]
                except Exception:
                    speed_val = None
            pause_val: Optional[float] = None
            if "pause" in tags:
                try:
                    pause_val = float(tags["pause"])  # seconds
                except Exception:
                    pause_val = None

            lines.append(Line(ts, text.strip(), voice, speed_val, pause_val))
    # Normalize: if any line has timestamps, require non-decreasing order and fill missing as None (treated as back-to-back)
    has_ts = any(l.start_s is not None for l in lines)
    if has_ts:
        last = -1.0
        for i, l in enumerate(lines):
            if l.start_s is not None:
                if l.start_s < last:
                    raise ValueError(f"Timestamps must be non-decreasing. Line {i+1}: {l.start_s} < {last}")
                last = l.start_s
    return lines


def ensure_model_dir(model_dir: Optional[str]) -> str:
    """Return a local path that contains the Kokoro-82M weights.
    If model_dir points to an existing directory with the files, use it.
    Otherwise, download from hexgrad/Kokoro-82M.
    """
    repo_id = "hexgrad/Kokoro-82M"
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    # snapshot_download returns the resolved local dir; it is idempotent.
    resolved = snapshot_download(repo_id=repo_id, local_dir=model_dir or None, local_dir_use_symlinks=True)
    return resolved


def make_pipeline(lang: str, model_path: str, device: Optional[str]) -> KPipeline:
    # KPipeline supports passing a local model file/dir via `model` (API is lightly documented but widely used in community).
    # Ensure `lang` matches the selected voice family (see README).
    kwargs = {"lang_code": lang}
    if model_path:
        kwargs["model"] = model_path
    if device:
        kwargs["device"] = device
    if KPipeline is None:
        raise RuntimeError("kokoro is not installed; pip install kokoro")
    pipe = KPipeline(**kwargs)
    return pipe


def gen_audio_for_text(pipe: KPipeline, text: str, voice: str, speed: float) -> np.ndarray:
    # Kokoro yields chunks; we stitch them end-to-end for one line
    audio_parts: List[np.ndarray] = []
    for _, _, audio in pipe(text, voice=voice, speed=speed, split_pattern=r"\n+"):
        # Ensure numpy float32 mono array
        wav = np.asarray(audio, dtype=np.float32)
        audio_parts.append(wav)
    if not audio_parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(audio_parts)


def gen_audio_for_text_xtts(xtts, text: str, voice: str, speed: float, lang: str = "en") -> np.ndarray:
    """Generate audio with XTTS and resample to SR=24000 for consistency.
    - voice: path to a speaker WAV file (6–10s works well)
    """
    if CoquiTTS is None:
        raise RuntimeError("Coqui TTS not installed. pip install TTS")
    wav, sr = xtts.tts(text=text, speaker_wav=voice, language=lang, speed=speed), xtts.synthesizer.output_sample_rate
    wav = np.asarray(wav, dtype=np.float32)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    return wav.astype(np.float32)


def build_tts_engine(engine: str, lang: str, model_path: Optional[str], device: Optional[str]):
    engine = (engine or "kokoro").lower()
    if engine == "kokoro":
        resolved = ensure_model_dir(model_path)
        pipe = make_pipeline(lang, resolved, device)
        return ("kokoro", pipe)
    elif engine == "xtts":
        if CoquiTTS is None:
            raise RuntimeError("Coqui TTS not installed. pip install TTS")
        model_name = os.environ.get("XTTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
        xtts = CoquiTTS(model_name)
        return ("xtts", xtts)
    else:
        raise ValueError(f"Unsupported TTS engine: {engine}")


def stitch_with_timestamps(
    pipe,
    lines: List[Line],
    voice: str,
    speed: float,
    per_line_dir: Optional[str] = None,
) -> np.ndarray:
    has_ts = any(l.start_s is not None for l in lines)
    timeline = []  # list of (start_s, audio_np)

    if per_line_dir:
        os.makedirs(per_line_dir, exist_ok=True)

    t_cursor = 0.0
    master: List[np.ndarray] = []

    for idx, line in enumerate(lines):
        # 1) generate speech for this line
        v = line.voice if getattr(line, "voice", None) else voice
        s = line.speed if getattr(line, "speed", None) is not None else speed
        audio = gen_audio_for_text(pipe, line.text, voice=v, speed=s)
        dur = len(audio) / SR
        if per_line_dir:
            sf.write(os.path.join(per_line_dir, f"{idx:04d}.wav"), audio, SR)

        # 2) If timestamps present, align to target start; otherwise, place back-to-back
        if has_ts and line.start_s is not None:
            # how much silence is needed from current cursor to target start?
            needed = max(0.0, line.start_s - t_cursor)
            if needed > 0:
                pad = np.zeros(int(round(needed * SR)), dtype=np.float32)
                master.append(pad)
                t_cursor += needed
        # 3) append voice audio
        master.append(audio)
        t_cursor += dur

        # Optional [pause=...] extra trailing silence
        if getattr(line, "pause", None):
            pad = np.zeros(int(round(line.pause * SR)), dtype=np.float32)
            master.append(pad)
            t_cursor += float(line.pause)

        # 4) If next line has a timestamp, ensure silence until that start
        if has_ts and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if nxt.start_s is not None:
                gap = max(0.0, nxt.start_s - t_cursor)
                if gap > 1e-6:
                    pad = np.zeros(int(round(gap * SR)), dtype=np.float32)
                    master.append(pad)
                    t_cursor += gap

    if not master:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(master)


def stitch_with_timestamps_multi(
    pipe,
    lines: List[Line],
    voices: Sequence[str],
    speed: float,
    per_line_dir: Optional[str] = None,
) -> np.ndarray:
    """Like stitch_with_timestamps but supports per-line voices (round-robin over voices)."""
    has_ts = any(l.start_s is not None for l in lines)
    if per_line_dir:
        os.makedirs(per_line_dir, exist_ok=True)

    t_cursor = 0.0
    master: List[np.ndarray] = []

    for idx, line in enumerate(lines):
        voice = voices[idx % len(voices)] if voices else "af_heart"
        s = line.speed if getattr(line, "speed", None) is not None else speed
        audio = gen_audio_for_text(pipe, line.text, voice=voice, speed=s)
        dur = len(audio) / SR
        if per_line_dir:
            sf.write(os.path.join(per_line_dir, f"{idx:04d}.wav"), audio, SR)

        if any(l.start_s is not None for l in lines) and line.start_s is not None:
            needed = max(0.0, line.start_s - t_cursor)
            if needed > 0:
                pad = np.zeros(int(round(needed * SR)), dtype=np.float32)
                master.append(pad)
                t_cursor += needed

        master.append(audio)
        t_cursor += dur

        # Optional per-line pause
        if getattr(line, "pause", None):
            pad = np.zeros(int(round(line.pause * SR)), dtype=np.float32)
            master.append(pad)
            t_cursor += float(line.pause)

        if has_ts and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if nxt.start_s is not None:
                gap = max(0.0, nxt.start_s - t_cursor)
                if gap > 1e-6:
                    pad = np.zeros(int(round(gap * SR)), dtype=np.float32)
                    master.append(pad)
                    t_cursor += gap

    if not master:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(master)


def stitch_with_timestamps_fn(
    synth_fn,
    lines: List[Line],
    voice: str,
    speed: float,
    per_line_dir: Optional[str] = None,
) -> np.ndarray:
    has_ts = any(l.start_s is not None for l in lines)
    master: List[np.ndarray] = []
    t_cursor = 0.0
    if per_line_dir:
        os.makedirs(per_line_dir, exist_ok=True)
    for idx, line in enumerate(lines):
        v = line.voice if getattr(line, "voice", None) else voice
        s = line.speed if getattr(line, "speed", None) is not None else speed
        audio = synth_fn(line.text, v, s)
        dur = len(audio) / SR
        if per_line_dir:
            sf.write(os.path.join(per_line_dir, f"{idx:04d}.wav"), audio, SR)

        if has_ts and line.start_s is not None:
            needed = max(0.0, line.start_s - t_cursor)
            if needed > 0:
                master.append(np.zeros(int(round(needed * SR)), dtype=np.float32))
                t_cursor += needed

        master.append(audio)
        t_cursor += dur

        if getattr(line, "pause", None):
            pad = np.zeros(int(round(line.pause * SR)), dtype=np.float32)
            master.append(pad)
            t_cursor += float(line.pause)

        if has_ts and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if nxt.start_s is not None:
                gap = max(0.0, nxt.start_s - t_cursor)
                if gap > 1e-6:
                    master.append(np.zeros(int(round(gap * SR)), dtype=np.float32))
                    t_cursor += gap

    if not master:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(master)


def stitch_with_timestamps_multi_fn(
    synth_fn,
    lines: List[Line],
    voices: Sequence[str],
    speed: float,
    per_line_dir: Optional[str] = None,
) -> np.ndarray:
    has_ts = any(l.start_s is not None for l in lines)
    master: List[np.ndarray] = []
    t_cursor = 0.0
    if per_line_dir:
        os.makedirs(per_line_dir, exist_ok=True)
    for idx, line in enumerate(lines):
        v = voices[idx % len(voices)] if voices else "af_heart"
        s = line.speed if getattr(line, "speed", None) is not None else speed
        audio = synth_fn(line.text, v, s)
        dur = len(audio) / SR
        if per_line_dir:
            sf.write(os.path.join(per_line_dir, f"{idx:04d}.wav"), audio, SR)

        if has_ts and line.start_s is not None:
            needed = max(0.0, line.start_s - t_cursor)
            if needed > 0:
                master.append(np.zeros(int(round(needed * SR)), dtype=np.float32))
                t_cursor += needed

        master.append(audio)
        t_cursor += dur

        if getattr(line, "pause", None):
            pad = np.zeros(int(round(line.pause * SR)), dtype=np.float32)
            master.append(pad)
            t_cursor += float(line.pause)

        if has_ts and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if nxt.start_s is not None:
                gap = max(0.0, nxt.start_s - t_cursor)
                if gap > 1e-6:
                    master.append(np.zeros(int(round(gap * SR)), dtype=np.float32))
                    t_cursor += gap

    if not master:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(master)


def _build_textgen(provider: str, model_id: Optional[str]):
    provider = (provider or "ollama").lower()
    if provider == "ollama":
        def do_gen(prompt: str, history: List[dict]) -> str:
            model_tag = model_id or os.environ.get("OLLAMA_MODEL", "gpt-oss:20b")
            return ollama_response(prompt, history, model=model_tag)
        return do_gen
    # Fallback to HF transformers
    try:
        from transformers import pipeline as hf_pipeline, AutoTokenizer
    except Exception:
        def do_gen_missing(prompt: str, history: List[dict]) -> str:
            return "Transformers not installed. pip install transformers accelerate"
        return do_gen_missing

    pipe = hf_pipeline(
        "text-generation",
        model=model_id or "mistralai/Mistral-7B-Instruct-v0.2",
        device_map="auto",
        trust_remote_code=True,
    )
    tok = None
    try:
        tok = AutoTokenizer.from_pretrained(model_id or "mistralai/Mistral-7B-Instruct-v0.2", trust_remote_code=True)
    except Exception:
        pass

    def do_gen_hf(prompt: str, history: List[dict]) -> str:
        if tok is not None and hasattr(tok, "apply_chat_template"):
            msgs = history + [{"role": "user", "content": prompt}]
            text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text_in = f"User: {prompt}\nAssistant:"
        out = pipe(text_in, max_new_tokens=256, do_sample=True, temperature=0.9, top_p=0.95)[0]["generated_text"]
        if out.startswith(text_in):
            out = out[len(text_in):]
        return out.strip().split("\nUser:", 1)[0].strip()
    return do_gen_hf


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Generate WAV with Kokoro-82M, honoring optional timestamps.")
    p.add_argument("--script", required=False, help="Path to a UTF-8 text file containing lines with optional [mm:ss] or [hh:mm:ss] timestamps.")
    p.add_argument("--prompt", required=False, help="Enter a Prompt to generate.")
    p.add_argument("--out", required=True, help="Output WAV path.")
    p.add_argument("--voice", default="af_heart", help="Kokoro voice id or path to a voice tensor .pt (default: af_heart).")
    p.add_argument("--lang", default="a", help="KPipeline lang code; must match the voice family (default: a for AmE).")
    p.add_argument("--speed", type=float, default=1.0, help="Speed multiplier (default: 1.0).")
    p.add_argument("--model-dir", default=None, help="Optional local directory for hexgrad/Kokoro-82M. Will be created/fetched if missing.")
    p.add_argument("--device", default=None, help="Optional torch device, e.g., 'mps', 'cpu', or 'cuda'.")
    p.add_argument("--per-line-dir", default=None, help="Optional directory to save each line's raw WAV before stitching.")
    # TTS engine selection
    p.add_argument("--tts-engine", choices=["kokoro", "xtts"], default="kokoro", help="TTS engine to use for synthesis.")
    # LLM selection for prompt mode
    p.add_argument("--model-provider", choices=["ollama", "hf"], default="ollama", help="Provider for text generation when using --prompt.")
    p.add_argument("--model", default=None, help="Model id/tag for the chosen provider (e.g., 'llama3.1' or 'mistralai/Mistral-7B-Instruct-v0.2').")
    # Multi-voice
    p.add_argument("--voices", default=None, help="Comma-separated Kokoro voice ids to alternate per line when using --script.")
    args = p.parse_args(argv)

    # Normalize/auto-correct language to match voice family if mismatched
    if args.voice and args.lang and isinstance(args.lang, str) and isinstance(args.voice, str):
        v0 = args.voice[0].lower()
        l0 = args.lang[0].lower()
        valid_langs = set('abefhijpz')  # per Kokoro README
        if v0 in valid_langs and v0 != l0:
            print(f"[vgen] Note: --lang '{args.lang}' does not match voice family '{args.voice}'. Using lang_code='{v0}'.")
            args.lang = v0

    # 0) Resolve model path (download if needed)
    # 0) Build TTS engine (kokoro or xtts)
    device = args.device
    if device is None and torch.backends.mps.is_available():
        device = "mps"
        print("[vgen] Auto-selected device: mps")
    engine_kind, engine_obj = build_tts_engine(args.tts_engine, args.lang, args.model_dir, device)
    def synth_fn(text: str, voice: str, speed: float) -> np.ndarray:
        if engine_kind == "kokoro":
            return gen_audio_for_text(engine_obj, text, voice=voice, speed=speed)
        else:
            # XTTS expects speaker_wav path or similar
            # If a Kokoro voice id is passed accidentally, synth will likely fail; user should pass WAV path.
            return gen_audio_for_text_xtts(engine_obj, text, voice=voice, speed=speed, lang=args.lang)

    # 2) Generate text or parse script
    if args.script:
        try:
            script_lines = parse_script(args.script)
            if not script_lines:
                raise SystemExit("[vgen] Script is empty after parsing.")
        except Exception as e:
            print(f"[vgen] Failed to parse script file: {e}", file=sys.stderr)
            return 1

        # 3) Synthesize & stitch with timestamps, possibly multi-voice
        voices_list: Optional[List[str]] = None
        if args.voices:
            voices_list = [v.strip() for v in args.voices.split(",") if v.strip()]
        if voices_list:
            audio = stitch_with_timestamps_multi_fn(synth_fn, script_lines, voices_list, speed=args.speed, per_line_dir=args.per_line_dir)
        else:
            audio = stitch_with_timestamps_fn(synth_fn, script_lines, voice=args.voice, speed=args.speed, per_line_dir=args.per_line_dir)
    else:
        prompt_text = args.prompt or input("Enter prompt: ")
        generate = _build_textgen(args.model_provider, args.model)
        text = generate(prompt_text, [])
        audio = synth_fn(text, args.voice, args.speed)

    # 4) Save
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    sf.write(args.out, audio, SR)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
