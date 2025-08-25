#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
from typing import List

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.panel import Panel

from gen.vgen import ensure_model_dir, make_pipeline, gen_audio_for_text, SR


def play(audio: np.ndarray, sr: int = SR):
    sd.play(audio, samplerate=sr, blocking=True)


def main(argv=None) -> int:
    console = Console()
    p = argparse.ArgumentParser(description="Preview custom voices quickly.")
    p.add_argument("--text", default="This is a sample of this voice.", help="Text to speak.")
    p.add_argument("--voices", nargs="*", help="Voice ids or paths (.pt) to preview.")
    p.add_argument("--save-dir", default=None, help="Optional directory to save previews as wav.")
    p.add_argument("--lang", default="a", help="Kokoro language code.")
    p.add_argument("--speed", type=float, default=1.0, help="Speed multiplier.")
    args = p.parse_args(argv)

    console.print(Panel.fit("Voice Preview", border_style="cyan"))

    # Discover voices if none provided
    voices: List[str] = args.voices or []
    if not voices:
        vdir = os.path.join("data", "voices")
        if os.path.isdir(vdir):
            voices = [os.path.join(vdir, fn) for fn in sorted(os.listdir(vdir)) if fn.endswith(".pt")]
    if not voices:
        console.print("[yellow]No voices provided or found in data/voices[/yellow]")
        return 1

    model_dir = ensure_model_dir(None)
    pipe = make_pipeline(args.lang, model_dir, None)

    for v in voices:
        console.print(f"Previewing [bold]{v}[/bold]…")
        audio = gen_audio_for_text(pipe, args.text, voice=v, speed=args.speed)
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            out = os.path.join(args.save_dir, f"preview_{os.path.basename(v)}.wav")
            sf.write(out, audio, SR)
            console.print(f"Saved preview to [cyan]{out}[/cyan]")
        play(audio)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

