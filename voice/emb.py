from __future__ import annotations
import json
import os
from typing import Iterable, Tuple

import numpy as np
import torch


def _load_wav(path: str, target_sr: int = 16000) -> np.ndarray:
    import librosa
    wav, sr = librosa.load(path, sr=target_sr, mono=True)
    return wav.astype(np.float32)


def _embed_resemblyzer(wavs: Iterable[np.ndarray]) -> np.ndarray:
    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder()
    segs = []
    for w in wavs:
        w = preprocess_wav(w, source_sr=16000)
        segs.append(w)
    emb = enc.embed_utterance(np.concatenate(segs))
    return emb.astype(np.float32)


def _embed_speechbrain(wavs: Iterable[np.ndarray]) -> np.ndarray:
    import torch
    from speechbrain.pretrained import EncoderClassifier
    # Model expects 16k mono waveforms
    classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
    wav_cat = torch.tensor(np.concatenate([w for w in wavs], axis=0)).unsqueeze(0)
    with torch.no_grad():
        emb = classifier.encode_batch(wav_cat).squeeze(0).squeeze(0).cpu().numpy()
    return emb.astype(np.float32)


def build_voice_embedding(audio_paths: Iterable[str], backend: str = "resemblyzer") -> Tuple[np.ndarray, str]:
    wavs = [_load_wav(p) for p in audio_paths]
    if backend == "resemblyzer":
        emb = _embed_resemblyzer(wavs)
        typ = "resemblyzer"
    else:
        emb = _embed_speechbrain(wavs)
        typ = "speechbrain"
    return emb, typ


def save_voice(name: str, emb: np.ndarray, typ: str, out_dir: str = "data/voices") -> str:
    os.makedirs(out_dir, exist_ok=True)
    pt_path = os.path.join(out_dir, f"{name}.pt")
    meta_path = os.path.join(out_dir, f"{name}.json")

    obj = {
        "type": typ,
        "embedding": torch.tensor(emb),
    }
    torch.save(obj, pt_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"type": typ, "dim": int(emb.shape[0])}, f, indent=2)
    return pt_path

