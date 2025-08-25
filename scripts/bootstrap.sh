#!/usr/bin/env bash
python3 -m venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
mkdir -p data/voices

# Requires ffmpeg installed on your system
#find data/voices -name "*.wav" | while read -r f; do
#  out="${f%.wav}_24k.wav"
#  ffmpeg -y -hide_banner -loglevel error -i "$f" -ar 24000 -ac 1 "$out"
#  mv "$out" "$f"
#done