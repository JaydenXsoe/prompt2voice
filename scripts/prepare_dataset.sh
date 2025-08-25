#!/usr/bin/env bash
set -euo pipefail

IN=${1:-data/voices}
OUT=${2:-data/voicebank.parquet}

python src/pipelines/build_voicebank.py --input_wavs "$IN" --out "$OUT" --method speechbrain
echo "Voicebank saved to $OUT"
