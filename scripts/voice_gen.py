#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
import queue
import sys
import time
import warnings
from typing import List, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from rich.console import Console
from rich.panel import Panel

from voice.emb import build_voice_embedding, save_voice
import librosa


SR_REC = 16000


def record_to_file(out_wav: str, device: Optional[int] = None) -> bool:
    console = Console()
    q: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):  # noqa: ANN001
        if status:
            console.print(f"[yellow]Audio status: {status}[/yellow]")
        q.put(indata.copy())

    # Preflight input devices
    try:
        default_in = sd.default.device[0]
        devs = sd.query_devices()
        console.print("Input devices:")
        for idx, d in enumerate(devs):
            if int(d.get("max_input_channels", 0)) > 0:
                mark = "*" if idx == default_in else " "
                console.print(f"  {mark} [{idx}] {d['name']} (in={d['max_input_channels']})")
    except Exception:
        pass

    console.print("Press Enter to start recording…")
    input()
    console.print("Recording… Press Enter again to stop.")
    buf: List[np.ndarray] = []
    start = time.time()
    started = False
    try:
        with sd.InputStream(samplerate=SR_REC, channels=1, dtype="float32", callback=callback, device=device):
            while True:
                try:
                    chunk = q.get(timeout=0.05)
                    buf.append(chunk.reshape(-1))
                    started = True
                except queue.Empty:
                    pass
                # stopwatch
                elapsed = time.time() - start
                print(f"\r[ {elapsed:6.2f} s ]", end="", file=sys.stderr)
                # stop on Enter
                import select
                r, _, _ = select.select([sys.stdin], [], [], 0.0)
                if r:
                    line = sys.stdin.readline()
                    if line.strip() == "":
                        break
    except Exception as e:
        console.print("[red]Failed to open microphone input.\n"
                      "- If on macOS and you clicked 'Don’t Allow', grant microphone permission in System Settings → Privacy & Security → Microphone for your terminal/python.\n"
                      "- Then restart the app and try again.\n"
                      f"Details: {e}")
        return False
    finally:
        print("", file=sys.stderr)

    if not buf or not started:
        console.print("[red]No audio captured. Check your input device and permissions.[/red]")
        return False
    wav = np.concatenate(buf) if buf else np.zeros(0, dtype=np.float32)
    # Basic sanity check
    if wav.size < SR_REC * 0.3 or float(np.max(np.abs(wav))) < 1e-4:
        console.print("[red]Recording too short or silent. Please try again.[/red]")
        return False
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    sf.write(out_wav, wav, SR_REC)
    console.print(f"Saved recording to [cyan]{out_wav}[/cyan]")
    return True


def vad_split(wav_path: str, out_dir: str, frame_ms: float = 30.0, hop_ms: float = 15.0, thr: float = 0.01, min_s: float = 0.5) -> List[str]:
    """Very simple energy-based VAD splitting.
    Returns a list of output segment file paths.
    """
    y, sr = librosa.load(wav_path, sr=SR_REC, mono=True)
    if y.size == 0:
        return []
    frame_len = int(sr * (frame_ms / 1000.0))
    hop_len = int(sr * (hop_ms / 1000.0))
    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
    mask = rms > thr
    # Build segments from mask
    segments = []
    in_seg = False
    start = 0
    for i, m in enumerate(mask):
        if m and not in_seg:
            in_seg = True
            start = i
        elif not m and in_seg:
            in_seg = False
            end = i
            s = start * hop_len
            e = min(len(y), end * hop_len)
            if (e - s) / sr >= min_s:
                segments.append((s, e))
    if in_seg:
        s = start * hop_len
        e = len(y)
        if (e - s) / sr >= min_s:
            segments.append((s, e))
    # Write segments
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    for idx, (s, e) in enumerate(segments):
        outp = os.path.join(out_dir, f"seg_{idx:03d}.wav")
        sf.write(outp, y[s:e], sr)
        paths.append(outp)
    return paths


def main(argv=None) -> int:
    console = Console()
    p = argparse.ArgumentParser(description="Create custom voice embeddings from mic or files.")
    p.add_argument("--name", required=True, help="Name for the saved voice (used for file names).")
    p.add_argument("--record", action="store_true", help="Record from mic to create dataset.")
    p.add_argument("--inputs", nargs="*", help="Existing audio files to use.")
    p.add_argument("--backend", choices=["resemblyzer", "speechbrain"], default="resemblyzer", help="Embedding backend.")
    p.add_argument("--from-dir", default=None, help="Directory to scan recursively for audio files (wav, mp3, flac).")
    p.add_argument("--input-device", type=int, default=None, help="Sounddevice input device index.")
    p.add_argument("--vad", action="store_true", help="Apply simple VAD to recorded audio and use segments for embedding.")
    args = p.parse_args(argv)

    console.print(Panel.fit("Voice Generator", subtitle="Create custom voices", border_style="green"))

    files: List[str] = []
    if args.record:
        out_wav = os.path.join("data", "voices", "datasets", args.name, f"rec_{int(time.time())}.wav")
        os.makedirs(os.path.dirname(out_wav), exist_ok=True)
        ok = record_to_file(out_wav, device=args.input_device)
        if not ok:
            return 1
        if args.vad:
            seg_dir = os.path.join(os.path.dirname(out_wav), "segments")
            segs = vad_split(out_wav, seg_dir)
            if segs:
                files.extend(segs)
            else:
                files.append(out_wav)
        else:
            files.append(out_wav)

    if args.inputs:
        files.extend(args.inputs)

    if args.from_dir:
        for root, _, fns in os.walk(args.from_dir):
            for fn in fns:
                if fn.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg")):
                    files.append(os.path.join(root, fn))

    if not files:
        console.print("[red]No audio provided. Use --record or --inputs[/red]")
        return 1

    # Suppress noisy third-party warnings
    warnings.filterwarnings("ignore", module="pkg_resources")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    console.print(f"Building embedding with [bold]{args.backend}[/bold] from {len(files)} file(s)…")
    emb, typ = build_voice_embedding(files, backend=args.backend)
    pt_path = save_voice(args.name, emb, typ)
    console.print(f"Saved voice to [cyan]{pt_path}[/cyan]")
    console.print("Use this voice with Kokoro by passing the saved .pt file as the --voice parameter.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
