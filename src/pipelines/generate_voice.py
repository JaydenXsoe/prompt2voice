import argparse, yaml, numpy as np
from pathlib import Path
from utils.audio_io import save_wav, norm

# NOTE: This is a thin wrapper. You must install the backend packages and provide model ids in configs/tts.yaml.
# It consumes either:
#   - persona text -> text encoder -> onnx mapper -> speaker embedding
#   - or '--spk-embed <.npy>' to bypass mapper
def text_to_embed(persona: str, onnx_mapper: str, text_encoder: str):
    from transformers import AutoTokenizer, AutoModel
    import onnxruntime as ort
    import torch
    tok = AutoTokenizer.from_pretrained(text_encoder)
    mdl = AutoModel.from_pretrained(text_encoder)
    with torch.no_grad():
        t = tok(persona, return_tensors="pt", truncation=True)
        e = mdl(**t).last_hidden_state.mean(dim=1).numpy()
    sess = ort.InferenceSession(onnx_mapper, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"text_embed": e.astype(np.float32)})[0]
    return out.squeeze(0)  # [spk_dim]

def run_xtts(text: str, spk_embed: np.ndarray, repo_id: str, sr: int):
    # Coqui XTTS inference (PyTorch). Requires TTS library.
    from TTS.api import TTS
    tts = TTS(model_name=repo_id, progress_bar=False, gpu=False)
    wav = tts.tts(text=text, speaker_wav=None, speaker_embedding=spk_embed.tolist())
    return np.asarray(wav, dtype=np.float32), sr

def run_openvoice(text: str, spk_embed: np.ndarray, repo_id: str, sr: int):
    # Placeholder: OpenVoice typically uses a reference wav or timbre token.
    # Here we would route spk_embed into the timbre/style control (requires model-specific hooks).
    raise NotImplementedError("Integrate OpenVoice timbre control here.")

def run_voicecraft(text: str, spk_embed: np.ndarray, repo_id: str, sr: int):
    # Placeholder for VoiceCraft pipeline.
    raise NotImplementedError("Integrate VoiceCraft inference here.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persona", default="neutral timbre, neutral speed, standard accent")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="xtts", choices=["xtts","openvoice","voicecraft"])
    ap.add_argument("--mapper-onnx", default="artifacts/mapper.onnx")
    ap.add_argument("--text-encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tts-config", default="configs/tts.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.tts_config))
    sr = cfg["audio"]["sample_rate"]

    spk_embed = text_to_embed(args.persona, args.mapper_onnx, args.text_encoder)

    if args.backend == "xtts":
        wav, _ = run_xtts(args.text, spk_embed, cfg["xtts"]["repo_id"], sr)
    elif args.backend == "openvoice":
        wav, _ = run_openvoice(args.text, spk_embed, cfg["openvoice"]["repo_id"], sr)
    else:
        wav, _ = run_voicecraft(args.text, spk_embed, cfg["voicecraft"]["repo_id"], sr)

    save_wav(args.out, norm(wav), sr)
    print(f"Saved {args.out}")

if __name__ == "__main__":
    main()
