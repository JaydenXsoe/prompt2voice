
# Prompt2Voice — Persona‑Prompted Unique Voices (ONNX‑ready)

**Goal:** Turn a **persona text prompt** into a **unique, realistic voice** without cloning a single real person.  
Pipeline: `Persona text → Style/Speaker embedding (mapper) → TTS backend (XTTS/OpenVoice/VoiceCraft) → Audio`.  
Both the **mapper** and **inference server** export/run with **ONNX Runtime**.

## Highlights
- **Realism-first baseline**: default to modern, high-quality open TTS (XTTS‑v2 / OpenVoice V2 / VoiceCraft — user selectable).
- **Non-clone uniqueness**: we **sample / interpolate** in embedding space to create novel voices that are not replicas of one person.
- **Promptable**: natural language persona (e.g., *"warm contralto, Toronto English, upbeat, ~170 wpm"*) → stable voice embedding you can save/reuse.
- **ONNX**: exporter for the text→embedding mapper + FastAPI server using onnxruntime.

> ⚠️ Weights for TTS backends are not bundled. Install and pull from Hugging Face / GitHub as needed.

## Quickstart

```bash
# 0) Python env
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Prepare a small training catalog (optional, improves persona control)
python src/pipelines/build_voicebank.py   --input_wavs ./data/voices   --out ./data/voicebank.parquet

# 2) Train text→embedding mapper (uses sentence embeddings + MLP projector)
python src/t2e_mapper/train.py --config configs/mapper.yaml

# 3) Export mapper to ONNX
python src/pipelines/export_onnx.py --model-path ./artifacts/mapper_best.pt --out ./artifacts/mapper.onnx

# 4) Generate a novel voice from persona (XTTS as default backend)
python src/pipelines/generate_voice.py   --persona "warm contralto, Canadian English, cheerful, 170 wpm"   --text "Welcome to Prompt2Voice. Every persona becomes a unique voice."   --out ./examples/avery.wav   --backend xtts

# 5) Serve
uvicorn src.server.app:app --host 0.0.0.0 --port 8000
```

## Backends (pick one at runtime)
- **XTTS‑v2** (Coqui) — multilingual, strong zero‑shot, great realism.
- **OpenVoice V2** — fast, high quality, MIT license, multi‑lingual.
- **VoiceCraft** — zero‑shot neural‑codec TTS with great robustness in the wild.

Configure in `configs/tts.yaml` or via CLI `--backend` and model tags.

## Data & Ethics
- Use **licensed** public datasets (VCTK/LibriTTS/MLS) for training the mapper and building the voicebank.
- This repo is built to **avoid cloning**. We generate novel voices by **interpolating/sampling** over many speakers’ embedding space.

## Structure
```
prompt2voice-2025-08-14-21-54/
  configs/
  data/
  examples/
  scripts/
  src/
    pipelines/        # end-to-end utilities, ONNX export, generation
    t2e_mapper/       # text→embedding model (train/export)
    server/           # FastAPI app using onnxruntime
    utils/            # shared helpers
```

## License
Code here is MIT; check each backend model's license before commercial use.

