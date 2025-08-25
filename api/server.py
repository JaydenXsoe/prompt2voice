#!/usr/bin/env python3
from __future__ import annotations
import base64
import os
import time
from typing import Optional, List

import numpy as np
import soundfile as sf
from fastapi import FastAPI
from pydantic import BaseModel

from gen.vgen import (
    ensure_model_dir,
    make_pipeline,
    parse_script,
    gen_audio_for_text,
    stitch_with_timestamps,
    stitch_with_timestamps_multi,
    SR,
)
from gen.model import ollama_response


app = FastAPI(title="Prompt2Voice API", version="0.1.0")


class SynthesizeRequest(BaseModel):
    prompt: Optional[str] = None
    script_text: Optional[str] = None  # optional raw script lines with timestamps
    out: Optional[str] = None
    voice: str = "af_heart"
    voices: Optional[str] = None  # comma-separated for multi-voice with script
    lang: str = "a"
    speed: float = 1.0
    model_provider: str = "ollama"  # ollama | hf
    model: Optional[str] = None     # e.g., llama3.1 or mistralai/Mistral-7B-Instruct-v0.2
    return_audio: bool = False      # include base64 audio in response


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    model_dir = ensure_model_dir(None)
    pipe = make_pipeline(req.lang, model_dir, None)

    audio: np.ndarray
    if req.script_text:
        # Parse script from provided text
        lines = []
        for raw in req.script_text.splitlines():
            raw = raw.rstrip("\n")
            if not raw.strip():
                continue
            # Reuse parse_script by writing to a temporary file-like? Implement quickly here:
            # Use same regex logic by creating a temporary file would be overkill; use helper directly
        # Simpler: write to temp file and call parse_script
        tmp_path = f"/tmp/p2v_script_{int(time.time()*1000)}.txt"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(req.script_text)
        try:
            script_lines = parse_script(tmp_path)
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        voices_list: Optional[List[str]] = None
        if req.voices:
            voices_list = [v.strip() for v in req.voices.split(",") if v.strip()]
        if voices_list:
            audio = stitch_with_timestamps_multi(pipe, script_lines, voices_list, speed=req.speed)
        else:
            audio = stitch_with_timestamps(pipe, script_lines, voice=req.voice, speed=req.speed)
    else:
        # Generate text from prompt via selected provider
        if req.model_provider.lower() == "hf":
            try:
                from transformers import pipeline as hf_pipeline
            except Exception as e:
                return {"error": f"Transformers not installed: {e}"}
            model_id = req.model or "mistralai/Mistral-7B-Instruct-v0.2"
            gen = hf_pipeline("text-generation", model=model_id, device_map="auto", trust_remote_code=True)
            text = gen(req.prompt or "", max_new_tokens=256, do_sample=True, temperature=0.9, top_p=0.95)[0]["generated_text"]
        else:
            text = ollama_response(req.prompt or "", history=[], model=req.model or os.environ.get("OLLAMA_MODEL", "gpt-oss:20b"))

        audio = gen_audio_for_text(pipe, text, voice=req.voice, speed=req.speed)

    # Save to output file
    out_path = req.out or os.path.join("data", "response", f"api_{int(time.time()*1000)}.wav")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sf.write(out_path, audio, SR)

    payload = {
        "out_path": out_path,
        "sr": SR,
        "duration_s": round(len(audio) / float(SR), 3),
    }

    if req.return_audio:
        payload["audio_base64"] = base64.b64encode(audio.astype(np.float32).tobytes()).decode("ascii")
        payload["dtype"] = "float32"
        payload["channels"] = 1

    return payload

# To run: uvicorn api.server:app --reload
