from fastapi import FastAPI
from pydantic import BaseModel
import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer, AutoModel
from utils.audio_io import save_wav, norm
import tempfile, base64

app = FastAPI(title="Prompt2Voice ONNX Server")

class SynthesizeReq(BaseModel):
    persona: str
    text: str
    return_base64: bool = True

# Load mapper ONNX and text encoder once
MAPPER_PATH = "artifacts/mapper.onnx"
TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
tok = AutoTokenizer.from_pretrained(TEXT_ENCODER)
txt_model = AutoModel.from_pretrained(TEXT_ENCODER)
sess = ort.InferenceSession(MAPPER_PATH, providers=["CPUExecutionProvider"])

def mapper(persona: str):
    import torch
    with torch.no_grad():
        t = tok(persona, return_tensors="pt", truncation=True)
        e = txt_model(**t).last_hidden_state.mean(dim=1).numpy().astype(np.float32)
    spk = sess.run(None, {"text_embed": e})[0]  # [1, spk_dim]
    return spk.squeeze(0)

def synthesize_xtts(text: str, spk_embed: np.ndarray, repo_id="coqui/XTTS-v2", sr=24000):
    from TTS.api import TTS
    tts = TTS(model_name=repo_id, progress_bar=False, gpu=False)
    wav = tts.tts(text=text, speaker_wav=None, speaker_embedding=spk_embed.tolist())
    return np.asarray(wav, dtype=np.float32), sr

@app.post("/synthesize")
def synthesize(req: SynthesizeReq):
    spk = mapper(req.persona)
    wav, sr = synthesize_xtts(req.text, spk)
    wav = norm(wav)
    if req.return_base64:
        import io, soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {"wav_base64": b64, "sample_rate": sr}
    else:
        tmp = tempfile.mktemp(suffix=".wav")
        save_wav(tmp, wav, sr)
        return {"path": tmp, "sample_rate": sr}
