#!/usr/bin/env python3
"""
Seed or enrich heuristic persona labels into the voicebank parquet.
Usage:
  python scripts/seed_labels.py --voicebank data/voicebank.parquet --mode heuristic
  python scripts/seed_labels.py --voicebank data/voicebank.parquet --mode neutral

Writes in-place by default; use --out to write to a new file.
"""
import argparse, re, numpy as np, pandas as pd
from pathlib import Path

TONES   = ["warm","bright","dark","crisp","rounded","airy","breathy","rich","clear","mellow"]
RATES   = ["slow","measured","moderate","brisk"]
GENDERS = ["contralto","alto","tenor","baritone","bass"]
ACCENTS = ["UK English","North American English","Canadian English","Irish English","Scottish English","Welsh English"]

def make_label(speaker_id: str) -> str:
    seed = int(re.sub(r"\D","", speaker_id) or 0)
    rng = np.random.default_rng(seed)
    return f"{rng.choice(TONES)} {rng.choice(GENDERS)}, {rng.choice(ACCENTS)}, {rng.choice(RATES)} pace"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voicebank", required=True)
    ap.add_argument("--mode", choices=["heuristic","neutral"], default="heuristic")
    ap.add_argument("--out", default=None, help="Optional output parquet path (defaults to in-place)")
    args = ap.parse_args()

    df = pd.read_parquet(args.voicebank)
    if args.mode == "neutral":
        df["text_prompt"] = "neutral timbre, neutral speed, standard accent"
    else:
        df["text_prompt"] = [make_label(s) for s in df["speaker_id"]]

    out = args.out or args.voicebank
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"[seed_labels] Wrote labels to {out} (mode={args.mode})")

if __name__ == "__main__":
    main()