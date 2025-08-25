from pathlib import Path
import soundfile as sf
import numpy as np

def save_wav(path: str, audio: np.ndarray, sr: int):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, sr)

def norm(audio: np.ndarray, peak: float=0.95):
    m = (np.max(np.abs(audio)) + 1e-9)
    return (audio / m) * peak
