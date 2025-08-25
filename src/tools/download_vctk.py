#!/usr/bin/env python3
"""
Download and materialize the VCTK dataset into a speaker-folder WAV tree:

data/voices/
  p225/*.wav
  p226/*.wav
  ...

Strategy:
1) Try Hugging Face (preferred): huggingface_hub.snapshot_download(repo_type="dataset").
   We try several common repo IDs for VCTK.
2) If HF fails, fallback to direct download from University of Edinburgh Datashare (large .zip/.tar.gz).
   This needs ~11GB free space. We'll stream the archive and extract only .wav files.
"""
import argparse, os, sys, shutil, tarfile, zipfile, re
from pathlib import Path

def _try_hf_download(target_dir: Path) -> bool:
    try:
        from huggingface_hub import snapshot_download, HfApi
    except Exception as e:
        print("[download_vctk] huggingface_hub not available or failed to import:", e)
        return False

    candidates = [
        "CSTR/VCTK",
        "edinburghcstr/vctk",
        "speechcolab/vctk",
        "datasets/VCTK",
        "vctk"
    ]

    api = HfApi()

    for rid in candidates:
        try:
            print(f"[download_vctk] Trying HF dataset repo: {rid}")
            local_dir = snapshot_download(repo_id=rid, repo_type="dataset", local_dir_use_symlinks=False)
            local_dir = Path(local_dir)
            count = 0
            for wav in local_dir.rglob("*.wav"):
                spk = None
                for part in wav.parts:
                    if re.fullmatch(r"p\d{3}", part.lower()):
                        spk = part
                        break
                if spk is None:
                    m = re.match(r"(p\d{3})[_-]", wav.name.lower())
                    spk = m.group(1) if m else "unknown"
                out_dir = target_dir / spk
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(wav, out_dir / wav.name)
                count += 1
            if count == 0:
                print(f"[download_vctk] Found repo {rid} but no .wav files detected; trying next")
                continue
            print(f"[download_vctk] Copied {count} wav files from HF repo {rid} into {target_dir}")
            return True
        except Exception as e:
            print(f"[download_vctk] Failed repo {rid}: {e}")
            continue
    return False

def _download_stream(url: str, chunk=1024*1024):
    import requests
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        for b in r.iter_content(chunk_size=chunk):
            if b:
                yield b

def _try_direct_download(target_dir: Path) -> bool:
    candidates = [
        "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",
        "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.tar.gz"
    ]
    import tempfile

    for url in candidates:
        try:
            print(f"[download_vctk] Trying direct URL: {url}")
            tmp = tempfile.NamedTemporaryFile(delete=False)
            with tmp as f:
                for chunk in _download_stream(url):
                    f.write(chunk)
            tmp_path = Path(tmp.name)
            if url.endswith(".zip"):
                with zipfile.ZipFile(tmp_path, 'r') as z:
                    names = z.namelist()
                    wavs = [n for n in names if n.lower().endswith(".wav")]
                    for n in wavs:
                        parts = Path(n).parts
                        spk = None
                        for p in parts:
                            if re.fullmatch(r"p\d{3}", p.lower()):
                                spk = p
                                break
                        spk = spk or "unknown"
                        out_dir = target_dir / spk
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with z.open(n) as src, open(out_dir/(Path(n).name), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                print(f"[download_vctk] Extracted WAVs from {url} into {target_dir}")
                tmp_path.unlink(missing_ok=True)
                return True
            elif url.endswith(".tar.gz"):
                with tarfile.open(tmp_path, "r:gz") as t:
                    members = [m for m in t.getmembers() if m.name.lower().endswith(".wav")]
                    for m in members:
                        parts = Path(m.name).parts
                        spk = next((p for p in parts if re.fullmatch(r"p\d{3}", p.lower())), "unknown")
                        out_dir = target_dir / spk
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with t.extractfile(m) as src, open(out_dir/(Path(m.name).name), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                print(f"[download_vctk] Extracted WAVs from {url} into {target_dir}")
                tmp_path.unlink(missing_ok=True)
                return True
        except Exception as e:
            print(f"[download_vctk] Direct download failed for {url}: {e}")
            continue
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/voices", help="Target directory for speaker-folder WAV tree")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("[download_vctk] Attempting Hugging Face download first...")
    if _try_hf_download(out):
        print("[download_vctk] Done via Hugging Face.")
        return

    print("[download_vctk] Falling back to direct download...")
    if _try_direct_download(out):
        print("[download_vctk] Done via direct download.")
        return

    print("[download_vctk] All download methods failed. Please fetch VCTK manually and extract to", out)
    sys.exit(2)

if __name__ == "__main__":
    main()