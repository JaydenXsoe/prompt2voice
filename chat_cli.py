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
import select
import warnings
from typing import List, Optional

import numpy as np
import soundfile as sf
import sounddevice as sd
import torch
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.logging import RichHandler
import logging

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

def _play_audio_with_skip(wav: np.ndarray, sr: int = 24000):
    """Play audio non-blocking and allow pressing Enter to skip playback."""
    if wav.ndim != 1:
        wav = np.mean(wav, axis=1) if wav.ndim == 2 else wav.reshape(-1)
    sd.play(wav, samplerate=sr, blocking=False)
    # Estimate duration
    duration = len(wav) / float(sr)
    start = time.time()
    try:
        while True:
            elapsed = time.time() - start
            if elapsed >= duration:
                break
            # Check for Enter availability on stdin (POSIX)
            try:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
                if rlist:
                    line = sys.stdin.readline()
                    if line.strip() == "":
                        sd.stop()
                        break
            except Exception:
                # Fallback: small sleep if select not supported
                time.sleep(0.05)
    finally:
        try:
            sd.stop()
        except Exception:
            pass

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
    console = Console()
    logging.basicConfig(level=logging.WARNING, handlers=[RichHandler(rich_tracebacks=False, markup=True)])
    # Pretty warnings
    def _showwarning(message, category, filename, lineno, file=None, line=None):
        console.print(f"{category.__name__}: {message}", style="yellow")
    warnings.showwarning = _showwarning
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
    p.add_argument("--ollama-model", default=None, help="Override Ollama model tag (also reads OLLAMA_MODEL env).")
    p.add_argument("--serve", action="store_true", help="Run the HTTP API server instead of the CLI.")
    p.add_argument("--host", default="127.0.0.1", help="API host when using --serve.")
    p.add_argument("--port", type=int, default=8000, help="API port when using --serve.")
    p.add_argument("--record-voice", metavar="NAME", default=None, help="Record mic and build a custom voice (saved in data/voices).")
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

    # Serve API if requested
    if args.serve:
        console.print("Starting API server…")
        try:
            import uvicorn
            from api.server import app
        except Exception as e:
            console.print(f"[red]Failed to import API server: {e}[/red]")
            return 1
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    # Voice recording workflow
    if args.record_voice:
        try:
            from scripts.voice_gen import main as voice_gen_main
        except Exception as e:
            console.print(f"[red]Voice generator not available: {e}[/red]")
            return 1
        return voice_gen_main(["--name", args.record_voice, "--record"])  # record interactively

    # Apply Ollama model override
    if args.ollama_model:
        os.environ["OLLAMA_MODEL"] = args.ollama_model

    # Prepare TTS
    console.print(Panel.fit("Prompt2Voice • Kokoro-82M TTS + LLM", subtitle="Interactive Voice Chat", style="bold cyan"))
    console.print("[bold]Resolving Kokoro-82M model…[/bold]")
    kokoro_path = ensure_model_dir(args.model_dir)
    tts_device = args.device
    if tts_device is None and torch.backends.mps.is_available():
        tts_device = "mps"
        console.print("Auto-selected TTS device: [green]mps[/green]")
    tts = make_pipeline(args.lang, kokoro_path, tts_device)

    # Prepare LLM
    if args.model.strip().lower() == "ollama":
        console.print("Using local Ollama model via gen.model.ollama_response().")
    else:
        console.print(f"Loading HF model: [magenta]{args.model}[/magenta]")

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

        console.print(Panel.fit(f"Assistant\n\n{reply}", title="Reply", border_style="blue"))
        console.print(f"Wrote latest: [cyan]{args.out}[/cyan]")
        console.print(f"Wrote turn file: [cyan]{turn_path}[/cyan]")

        if not args.no_play:
            try:
                console.print("Press Enter to skip playback…", style="dim")
                _play_audio_with_skip(audio, sr=VSR)
            except Exception as e:
                print(f"[chat_cli] Playback failed: {e}", file=sys.stderr)

    # One-off mode
    if args.prompt is not None:
        handle_one(args.prompt, 0)
        return 0

    # Interactive mode
    console.print("\n[bold]Interactive mode[/bold]. Type your message and press Enter.")
    console.print("Commands: /help, /exit, /quit, /repeat, /record <name> [backend] [device_id], /preview <voice>, /voices\n", style="dim")
    last_audio = None
    turn = 0
    while True:
        try:
            user_in = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye.")
            break

        if user_in.lower() in {"/exit", "/quit"}:
            console.print("Bye.")
            break
        if user_in.lower() == "/help":
            table = Table(title="Prompt2Voice Commands")
            table.add_column("Command", style="cyan")
            table.add_column("Description")
            table.add_row("/help", "Show this help")
            table.add_row("/repeat", "Replay last audio")
            table.add_row("/voices", "List available custom voices in data/voices")
            table.add_row("/preview <voice>", "Preview a specific voice with a sample sentence")
            table.add_row("/record <name> [backend] [device_id]", "Record mic and create a custom voice; backend resemblyzer|speechbrain; optional sounddevice input index")
            table.add_row("/exit, /quit", "Exit the program")
            console.print(table)
            continue
        if user_in.lower().startswith("/record"):
            parts = user_in.split()
            if len(parts) < 2:
                console.print("Usage: /record <name> [backend] [device_id]")
            else:
                name = parts[1]
                backend = None
                device_id = None
                if len(parts) >= 3 and parts[2] in {"resemblyzer", "speechbrain"}:
                    backend = parts[2]
                if len(parts) >= 4:
                    try:
                        device_id = int(parts[3])
                    except Exception:
                        device_id = None
                try:
                    from scripts.voice_gen import main as voice_gen_main
                    args_list = ["--name", name, "--record"]
                    if backend:
                        args_list += ["--backend", backend]
                    if device_id is not None:
                        args_list += ["--input-device", str(device_id)]
                    voice_gen_main(args_list)  # interactive
                except Exception as e:
                    console.print(f"[red]Voice generator not available: {e}[/red]")
            continue
        if user_in.lower().startswith("/preview"):
            parts = user_in.split(maxsplit=1)
            if len(parts) < 2:
                console.print("Usage: /preview <voice>")
            else:
                voice = parts[1].strip()
                console.print(f"Previewing voice [bold]{voice}[/bold]…")
                sample_text = "This is a short sample of this voice."
                audio = _gen_tts(tts, sample_text, voice=voice, speed=args.speed)
                try:
                    console.print("Press Enter to skip playback…", style="dim")
                    _play_audio_with_skip(audio, sr=VSR)
                except Exception as e:
                    print(f"[chat_cli] Preview playback failed: {e}", file=sys.stderr)
            continue
        if user_in.lower() == "/voices":
            voices_dir = os.path.join("data", "voices")
            if not os.path.isdir(voices_dir):
                console.print("No voices found.")
            else:
                rows = []
                for fn in sorted(os.listdir(voices_dir)):
                    if fn.endswith(".pt"):
                        rows.append(fn[:-3])
                if rows:
                    console.print("Available voices:")
                    for r in rows:
                        console.print(f" - {r}")
                else:
                    console.print("No voices found.")
            continue
        if user_in.lower() == "/repeat":
            if last_audio is not None and not args.no_play:
                try:
                    console.print("Press Enter to skip playback…", style="dim")
                    _play_audio_with_skip(last_audio, sr=VSR)
                except Exception as e:
                    print(f"[chat_cli] Replay failed: {e}", file=sys.stderr)
            else:
                console.print("No audio to repeat.", style="dim")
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

        console.print(Panel.fit(f"Assistant\n\n{reply_text}", title="Reply", border_style="blue"))
        console.print(f"Wrote latest: [cyan]{args.out}[/cyan]")
        console.print(f"Wrote turn file: [cyan]{turn_path}[/cyan]")

        last_audio = audio
        if not args.no_play:
            try:
                console.print("Press Enter to skip playback…", style="dim")
                _play_audio_with_skip(audio, sr=VSR)
            except Exception as e:
                print(f"[chat_cli] Playback failed: {e}", file=sys.stderr)
        turn += 1

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
