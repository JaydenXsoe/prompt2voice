import os, argparse, glob, numpy as np, pandas as pd
from pathlib import Path
from tqdm import tqdm

# Choose one embedding extractor at runtime (speechbrain or resemblyzer)
def extract_embedding(wav_path: str, method: str='speechbrain') -> np.ndarray:
    if method == 'speechbrain':
        from speechbrain.pretrained import EncoderClassifier
        # ECAPA-TDNN x-vector (192 dims typical)
        model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
        emb = model.encode_batch(wav_path).squeeze().detach().cpu().numpy()
        return emb
    elif method == 'resemblyzer':
        from resemblyzer import VoiceEncoder, preprocess_wav
        import numpy as np
        wav = preprocess_wav(wav_path)
        enc = VoiceEncoder()
        emb = enc.embed_utterance(wav)
        return emb
    else:
        raise ValueError("Unknown method")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_wavs", required=True, help="Folder of .wav files organized by speaker_id/clip.wav or flat")
    ap.add_argument("--out", required=True, help="Output parquet path")
    ap.add_argument("--method", default="speechbrain", choices=["speechbrain","resemblyzer"])
    args = ap.parse_args()

    rows = []
    wavs = glob.glob(os.path.join(args.input_wavs, "**/*.wav"), recursive=True)
    for w in tqdm(wavs, desc="Embedding"):
        spk = Path(w).parent.name  # assumes speaker folder; override as needed
        emb = extract_embedding(w, method=args.method)
        rows.append({"wav_path": w, "speaker_id": spk, "embedding": emb.astype(np.float32)})

    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    print(f"Saved {len(df)} entries to {args.out}")

if __name__ == "__main__":
    main()
