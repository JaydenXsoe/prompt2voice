# src/p2v_api_client.py
from __future__ import annotations
from pathlib import Path
from typing import Optional
import base64, requests

class P2VApiClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def synthesize(
        self,
        persona: str,
        text: str,
        return_base64: bool = True,
    ) -> bytes:
        url = f"{self.base_url}/synthesize"
        r = requests.post(url, json={"persona": persona, "text": text, "return_base64": return_base64}, timeout=180)
        r.raise_for_status()
        data = r.json()
        if return_base64:
            return base64.b64decode(data["wav_base64"])
        raise RuntimeError("Set return_base64=True or use synthesize_to_file for file output.")

    def synthesize_to_file(
        self,
        persona: str,
        text: str,
        out_path: str | Path,
    ) -> str:
        wav_bytes = self.synthesize(persona, text, return_base64=True)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(wav_bytes)
        return str(out_path)

    def synthesize_file(
        self,
        persona_file: str | Path,
        prompt_file: str | Path,
        out_path: str | Path,
        reference_wav: Optional[str | Path] = None,
        return_base64: bool = True,
    ) -> str:
        """Calls POST /synthesize_file with multipart form-data."""
        url = f"{self.base_url}/synthesize_file"
        files = {
            "persona_file": ("persona.txt", open(persona_file, "rb"), "text/plain"),
            "prompt_file": ("script.txt", open(prompt_file, "rb"), "text/plain"),
        }
        if reference_wav:
            files["reference_wav"] = ("ref.wav", open(reference_wav, "rb"), "audio/wav")
        r = requests.post(url, files=files, data={"return_base64": str(return_base64).lower()}, timeout=180)
        r.raise_for_status()
        data = r.json()
        if return_base64:
            wav_bytes = base64.b64decode(data["wav_base64"])
            out_path = Path(out_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(wav_bytes)
            return str(out_path)
        else:
            # server may return {"path": "/tmp/....wav"}
            return data["path"]