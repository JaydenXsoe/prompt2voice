"""
Prompt2Voice client — importable helpers for persona → speech.

Usage:
    from p2v_client import synthesize_persona_to_wav

    synthesize_persona_to_wav(
        persona_text=open("data/personas/avery.txt").read(),
        script_text=open("episode_script.txt").read(),
        out_path="episode_narration.wav",
        mapper_onnx="artifacts/mapper.onnx",
        text_encoder="sentence-transformers/all-MiniLM-L6-v2",
        backend="xtts",
        reference_wav=None,
        sample_rate=24000,
    )

Notes:
- Only the XTTS backend is implemented here. Extend as needed.
- This module has *no* CLI or Typer dependencies.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional

__all__ = [
    "synthesize_persona_to_wav",
    "synthesize_from_files",
]

def synthesize_persona_to_wav(
    persona_text: str,
    script_text: str,
    out_path: str | Path,
    mapper_onnx: str | Path = "artifacts/mapper.onnx",
    text_encoder: str = "sentence-transformers/all-MiniLM-L6-v2",
    backend: str = "xtts",
    reference_wav: Optional[str | Path] = None,
    sample_rate: int = 24000,
) -> str:
    """Synthesize speech using a persona prompt (and optional reference WAV).

    Returns the output path written.
    """
    import onnxruntime as ort
    import numpy as np
    from transformers import AutoTokenizer, AutoModel
    from TTS.api import TTS
    import soundfile as sf
    import torch

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Text → embedding (sentence encoder)
    tok = AutoTokenizer.from_pretrained(text_encoder)
    mdl = AutoModel.from_pretrained(text_encoder)
    with torch.no_grad():
        t = tok(persona_text, return_tensors="pt", truncation=True)
        e = mdl(**t).last_hidden_state.mean(dim=1).numpy().astype("float32")

    # Map to speaker/style embedding via ONNX mapper
    sess = ort.InferenceSession(str(mapper_onnx), providers=["CPUExecutionProvider"])
    spk = sess.run(None, {"text_embed": e})[0].squeeze(0)

    # Backend (XTTS)
    if backend != "xtts":
        raise ValueError("Only 'xtts' backend is supported in p2v_client for now.")
    tts = TTS(model_name="coqui/XTTS-v2", progress_bar=False, gpu=False)

    speaker_wav_arg = str(reference_wav) if reference_wav else None
    wav = tts.tts(
        text=script_text,
        speaker_wav=speaker_wav_arg,
        speaker_embedding=None if speaker_wav_arg else spk.tolist(),
    )

    # Normalize and write
    wav = np.asarray(wav, dtype=np.float32)
    wav = (wav / (np.max(np.abs(wav)) + 1e-9)) * 0.95

    sf.write(str(out_path), wav, sample_rate)
    return str(out_path)


def synthesize_from_files(
    persona_file: str | Path,
    script_file: str | Path,
    out_path: str | Path,
    mapper_onnx: str | Path = "artifacts/mapper.onnx",
    text_encoder: str = "sentence-transformers/all-MiniLM-L6-v2",
    backend: str = "xtts",
    reference_wav: Optional[str | Path] = None,
    sample_rate: int = 24000,
) -> str:
    """Convenience wrapper to read persona/script from files and synthesize."""
    persona_text = Path(persona_file).read_text()
    script_text = Path(script_file).read_text()
    return synthesize_persona_to_wav(
        persona_text=persona_text,
        script_text=script_text,
        out_path=out_path,
        mapper_onnx=mapper_onnx,
        text_encoder=text_encoder,
        backend=backend,
        reference_wav=reference_wav,
        sample_rate=sample_rate,
    )