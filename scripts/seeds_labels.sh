# Heuristic (varied) labels
python3 scripts/seed_labels.py --voicebank data/voicebank.parquet --mode heuristic

# Neutral labels
python3 scripts/seed_labels.py --voicebank data/voicebank.parquet --mode neutral

# Write to a new file if you want to preserve the original:
python3 scripts/seed_labels.py --voicebank data/voicebank.parquet --mode heuristic --out data/voicebank_labeled.parquet