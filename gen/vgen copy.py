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
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

# Use the shared Ollama chat helper
from gen.model import ollama_response

# huggingface_hub is preferred over shelling out to `huggingface-cli`.
# It will share the same cache under HF_HOME/HF_HUB_CACHE if set.
from huggingface_hub import snapshot_download

try:
    from kokoro import KPipeline
except Exception as e:  # pragma: no cover
    print("[vgen] Failed to import kokoro. Did you `pip install kokoro soundfile huggingface_hub`?", file=sys.stderr)
    raise

PYTORCH_ENABLE_MPS_FALLBACK=1

SR = 24000
TIMESTAMP_RE = re.compile(r"^\s*\[(?P<h>\d{1,2}:)?(?P<m>\d{1,2}):(?P<s>\d{2})(?:\.(?P<ms>\d{1,3}))?\]\s*(?P<text>.*)$")

@dataclass
class Line:
    start_s: Optional[float]  # None if no timestamp present
    text: str


def parse_script(path: str) -> List[Line]:
    lines: List[Line] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f.read().splitlines():
            if not raw.strip():
                continue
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
                text = m.group("text").strip()
                lines.append(Line(total, text))
            else:
                lines.append(Line(None, raw.strip()))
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


def stitch_with_timestamps(
    pipe: KPipeline,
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
        audio = gen_audio_for_text(pipe, line.text, voice=voice, speed=speed)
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
    print("[vgen] Resolving Kokoro-82M model…")
    model_path = ensure_model_dir(args.model_dir)
    print(f"[vgen] Using model at: {model_path}")

    # 1) Build pipeline
    device = args.device
    if device is None and torch.backends.mps.is_available():
        device = "mps"
        print("[vgen] Auto-selected device: mps")

    pipe = make_pipeline(args.lang, model_path, device)

    # 2) Parse script or prompt
    if args.script:
        try:
            script_lines = parse_script(args.script)
            if not script_lines:
                raise SystemExit("[vgen] Script is empty after parsing.")
        except Exception as e:
            print(f"[vgen] Failed to parse script file: {e}", file=sys.stderr)
            return 1
    else:
        prompt_text = args.prompt
        if prompt_text is None:
            prompt_text = input("Enter prompt: ")

    # Generate text via local Ollama and feed into TTS
    resp = ollama_response(prompt_text)

    # 3) Synthesize & stitch
    #print(f"[vgen] Generating {len(script_lines)} line(s)…")
    #audio = stitch_display(ch_with_timestamps(pipe, script_lines, voice=args.voice, speed=args.speed, per_line_dir=args.per_line_dir)

    # 4) Save
    pipeline = KPipeline(lang_code='a')
    generator = pipeline(resp, voice='af_heart')
    for i, (gs, ps, audio) in enumerate(generator):
        print(i, gs, ps)
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        sf.write(args.out, audio, SR)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
