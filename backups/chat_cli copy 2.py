#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive voice chat CLI:
- Generates text with a local Hugging Face model (e.g., 'gpt-oss:20b', or any 'org/model').
- Speaks responses via Kokoro-82M (using vgen.py functions).
- Plays audio directly and saves to data/response/voice.wav (plus per-turn files).

Requirements:
  pip install -U transformers accelerate torch soundfile sounddevice huggingface_hub

Run examples:
  # One-off prompt
  python prompt2voice/chat_cli.py --prompt "Summarize Rust ownership." --voice af_heart --lang a

  # Interactive loop with a custom model id and MPS audio playback
  PYTORCH_ENABLE_MPS_FALLBACK=1 python prompt2voice/chat_cli.py \
    --model tiiuae/falcon-7b-instruct --voice af_heart --lang a

Notes:
- Large models (20B) are heavy; pick something your hardware can run.
- If the model is chat-formatted, use --chat to use a simple chat template.
"""

from __future__ import annotations
import argparse
import os
import sys
import time
from typing import List, Optional

import numpy as np
import soundfile as sf
import sounddevice as sd
import torch

# Local import from vgen.py
# Make sure PYTHONPATH includes repo root or run from repo root.
from gen.vgen import (
    ensure_model_dir,
    make_pipeline,
    Line,
    stitch_with_timestamps,
    gen_audio_for_text,  # might be handy for direct text => audio
    SR as VSR,
)

try:
    from gen.model import ollama_response as _ollama_response
    print("_ollama_response loaded")
    #from transformers import pipeline, AutoTokenizer
except Exception as e:
    _ollama_response = None

def _play_audio_float32_mono(wav: np.ndarray, sr: int = 24000):
    """
    Play a float32 mono numpy waveform via sounddevice.
    """
    if wav.ndim != 1:
        wav = np.mean(wav, axis=1) if wav.ndim == 2 else wav.reshape(-1)
    sd.play(wav, samplerate=sr, blocking=True)

def _save_audio(path: str, wav: np.ndarray, sr: int = 24000):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, wav, sr)

def _gen_tts(pipe, text: str, voice: str, speed: float) -> np.ndarray:
    """
    Use vgen's chunked generation; we pass a single line (no timestamps).
    """
    return gen_audio_for_text(pipe, text, voice=voice, speed=speed)

def _build_textgen(model_id: str, device: Optional[str], chat: bool):
    """
    Build a text-generation pipeline that works for both chat and plain models.
    """

    if isinstance(model_id, str) and model_id.strip().lower() == "ollama":
        if _ollama_response is None:
            print("_ollama_response = None")
            def do_gen_err(prompt: str, history: List[dict]) -> str:
                return "Local Ollama model is not available (gen/model.py missing or import failed)."
            return do_gen_err

        def do_gen_ollama(prompt: str, history: List[dict]) -> str:
            try:
                # Allow override via env; default to a widely available model
                ollama_model = os.environ.get("OLLAMA_MODEL", "gpt-oss:20b")
                reply = _ollama_response(prompt, history, model=ollama_model)
                # _ollama_response returns a plain string
                return reply
            except Exception as e:
                print(f"[chat_cli] ollama_response() failed: {e}", file=sys.stderr)
                return "Sorry, the local model failed to generate a response."
        return do_gen_ollama

    #resp = do_gen_ollama()
    # Lazy import transformers only for HF models
    try:
        from transformers import pipeline as hf_pipeline, AutoTokenizer
    except Exception as e:
        def do_gen_missing(prompt: str, history: List[dict]) -> str:
            return "Transformers is not installed. Run: pip install -U transformers accelerate"
        return do_gen_missing

    gen_kwargs = dict(
        max_new_tokens=256,
        do_sample=True,
        temperature=0.9,
        top_p=0.95,
        repetition_penalty=1.05,
    )
    # device_map="auto" lets accelerate spread layers; fp16/bf16 if possible.
    pipe = hf_pipeline(
        "text-generation",
        model=model_id,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else None,
        # trust_remote_code lets some chat models use custom generation
        trust_remote_code=True,
    )
    tok = None
    try:
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        pass
    
    def do_gen_hf(prompt: str, history: List[dict]) -> str:
        if chat and tok is not None and hasattr(tok, "apply_chat_template"):
            msgs = history + [{"role": "user", "content": prompt}]
            text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            # simple instruction prompt
            text_in = f"User: {prompt}\nAssistant:"

        out = pipe(text_in, **gen_kwargs)[0]["generated_text"]
        # Heuristic to cut off the input portion for plain generators:
        if out.startswith(text_in):
            out = out[len(text_in):]
        # Trim common stop artifacts
        out = out.strip().split("\nUser:", 1)[0].strip()
        return out
    return do_gen_hf

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Interactive voice chatbot using Kokoro-82M TTS + local HF model.")
    # LLM args
    p.add_argument("--model", default="ollama", #default="tiiuae/falcon-7b-instruct",
                   help="HF model id or local path (e.g., 'gpt-oss:20b', 'mistralai/Mistral-7B-Instruct-v0.2').")
    p.add_argument("--chat", action="store_true",
                   help="Use a basic chat template if tokenizer supports it (recommended for chat models).")
    # TTS args
    p.add_argument("--voice", default="af_heart", help="Kokoro voice id (e.g., af_heart).")
    p.add_argument("--lang", default="a", help="Kokoro language code family (first letter should match voice, e.g., 'a').")
    p.add_argument("--speed", type=float, default=1.0, help="TTS speed multiplier.")
    p.add_argument("--model-dir", default=None, help="Local dir for hexgrad/Kokoro-82M (auto-downloaded if needed).")
    p.add_argument("--device", default=None, help="TTS torch device: mps|cpu|cuda. (Defaults to mps if available).")
    p.add_argument("--prompt", default=None, help="One-off prompt; if omitted, starts interactive loop.")
    p.add_argument("--no-play", action="store_true", help="Disable playback (still writes WAV files).")
    p.add_argument("--out", default="data/response/voice.wav", help="Path for the latest voice WAV.")
    p.add_argument("--out-dir", default="data/response/turns", help="Directory that stores per-turn WAVs.")
    args = p.parse_args(argv)

    # Normalize voice/lang family (same heuristic as in vgen)
    v0 = args.voice[0].lower() if args.voice else None
    l0 = args.lang[0].lower() if args.lang else None
    valid_langs = set("abefhijpz")
    if v0 in valid_langs and l0 and v0 != l0:
        print(f"[chat_cli] Note: --lang '{args.lang}' does not match voice family '{args.voice}'. Using '{v0}'.")
        args.lang = v0

    # Prepare TTS
    print("[chat_cli] Resolving Kokoro-82M model …")
    kokoro_path = ensure_model_dir(args.model_dir)
    tts_device = args.device
    if tts_device is None and torch.backends.mps.is_available():
        tts_device = "mps"
        print("[chat_cli] Auto-selected TTS device: mps")
    tts = make_pipeline(args.lang, kokoro_path, tts_device)

    # Prepare LLM
    if args.model.strip().lower() == "ollama":
        print("[chat_cli] Using local Ollama model via gen.model.ollama_response().")
    else:
        print(f"[chat_cli] Loading HF model: {args.model}")

    generate = _build_textgen(args.model, device="mps", chat=args.chat)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # System prompt is injected inside gen.model.ollama_response(); keep runtime history user/assistant only.
    history: List[dict] = []

    def handle_one(prompt_text: str, turn_idx: int):
        # 1) Generate text
        reply = generate(prompt_text, history)
        history.append({"role": "user", "content": prompt_text})
        history.append({"role": "assistant", "content": reply})

        # 2) TTS
        audio = _gen_tts(tts, reply, voice=args.voice, speed=args.speed)

        # 3) Save + optionally play
        # rolling output
        _save_audio(args.out, audio, VSR)
        # per-turn file
        turn_path = os.path.join(args.out_dir, f"turn_{turn_idx:04d}.wav")
        _save_audio(turn_path, audio, VSR)

        print(f"\nAssistant:\n{reply}\n")
        print(f"[chat_cli] Wrote latest: {args.out}")
        print(f"[chat_cli] Wrote turn file: {turn_path}")

        if not args.no_play:
            try:
                _play_audio_float32_mono(audio, sr=VSR)
            except Exception as e:
                print(f"[chat_cli] Playback failed: {e}", file=sys.stderr)

    # One-off mode
    if args.prompt is not None:
        handle_one(args.prompt, 0)
        return 0

    # Interactive mode
    print("\n[chat_cli] Interactive mode. Type your message and press Enter.")
    print("  Commands: /exit, /quit to leave; /repeat to replay last audio.\n")
    last_audio = None
    turn = 0
    while True:
        try:
            user_in = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[chat_cli] Bye.")
            break

        if user_in.lower() in {"/exit", "/quit"}:
            print("[chat_cli] Bye.")
            break
        if user_in.lower() == "/repeat":
            if last_audio is not None and not args.no_play:
                try:
                    _play_audio_float32_mono(last_audio, sr=VSR)
                except Exception as e:
                    print(f"[chat_cli] Replay failed: {e}", file=sys.stderr)
            else:
                print("[chat_cli] No audio to repeat.")
            continue
        if not user_in:
            continue

        # run one turn
        reply_text = generate(user_in, history)
        history.append({"role": "user", "content": user_in})
        history.append({"role": "assistant", "content": reply_text})

        audio = _gen_tts(tts, reply_text, voice=args.voice, speed=args.speed)
        _save_audio(args.out, audio, VSR)
        turn_path = os.path.join(args.out_dir, f"turn_{turn:04d}.wav")
        _save_audio(turn_path, audio, VSR)

        print(f"\nAssistant:\n{reply_text}\n")
        print(f"[chat_cli] Wrote latest: {args.out}")
        print(f"[chat_cli] Wrote turn file: {turn_path}")

        last_audio = audio
        if not args.no_play:
            try:
                _play_audio_float32_mono(audio, sr=VSR)
            except Exception as e:
                print(f"[chat_cli] Playback failed: {e}", file=sys.stderr)
        turn += 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
