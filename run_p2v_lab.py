#!/usr/bin/env python3
"""
Prompt2Voice Lab Runner — single-file orchestrator

This CLI aggregates dataset download, voicebank building, persona label seeding,
mapper training + ONNX export, generation, and serving — so you can run the
whole pipeline from one entry point.

It will prefer the project modules if present (src/...), but also includes
fallback implementations for key steps so it works out of the box.

Usage examples:
  python3 run_p2v_lab.py download-vctk --out data/voices
  python3 run_p2v_lab.py build-voicebank --input-wavs data/voices --out data/voicebank.parquet
  python3 run_p2v_lab.py seed-labels --voicebank data/voicebank.parquet --mode heuristic
  python3 run_p2v_lab.py train-mapper --config configs/mapper.yaml
  python3 run_p2v_lab.py export-onnx --model-path artifacts/mapper_best.pt --out artifacts/mapper.onnx
  python3 run_p2v_lab.py generate --persona "warm contralto, Canadian English" --text "Hello" --out examples/voice.wav --backend xtts
  python3 run_p2v_lab.py serve --host 0.0.0.0 --port 8000

Tip: run `python3 run_p2v_lab.py quickstart` for a guided flow.
"""
from __future__ import annotations
import os, sys, re, io, shutil, tarfile, zipfile, tempfile, importlib, json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich import box

app = typer.Typer(add_completion=False, no_args_is_help=True)

# --- Helpers -----------------------------------------------------------------
PROJ_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJ_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Graceful import helpers

def _try_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _ensure_packages(pkgs: list[str]):
    missing = []
    for p in pkgs:
        try:
            importlib.import_module(p)
        except Exception:
            missing.append(p)
    if missing:
        typer.echo(f"[!] Missing packages: {', '.join(missing)}\n    pip install -r requirements.txt\n    (or) pip install {' '.join(missing)}")
        raise typer.Exit(2)

# --- Persistent profile -------------------------------------------------------
PROFILE_PATH = Path.home() / ".p2v_profile.yaml"

def load_profile():
    try:
        import yaml
        if PROFILE_PATH.exists():
            return yaml.safe_load(PROFILE_PATH.read_text()) or {}
    except Exception:
        pass
    return {}

def save_profile(data: dict):
    try:
        import yaml
        PROFILE_PATH.write_text(yaml.safe_dump(data or {}, sort_keys=False))
    except Exception:
        pass


# --- Fallback implementations (download + labels + build voicebank) ----------

# 1) Download VCTK (Hugging Face first, fallback to Datashare)

def hf_download_vctk(target_dir: Path) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        typer.echo(f"[download] huggingface_hub not available: {e}")
        return False

    candidates = [
        "CSTR/VCTK",
        "edinburghcstr/vctk",
        "speechcolab/vctk",
        "datasets/VCTK",
        "vctk",
    ]

    import numpy as np
    count_total = 0
    for rid in candidates:
        try:
            typer.echo(f"[download] Trying HF dataset repo: {rid}")
            local_dir = Path(snapshot_download(repo_id=rid, repo_type="dataset", local_dir_use_symlinks=False))
            n = 0
            for wav in local_dir.rglob("*.wav"):
                spk = None
                for part in wav.parts:
                    if re.fullmatch(r"p\d{3}", part.lower()):
                        spk = part; break
                if spk is None:
                    m = re.match(r"(p\d{3})[_-]", wav.name.lower())
                    spk = m.group(1) if m else "unknown"
                out_dir = target_dir / spk
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(wav, out_dir / wav.name)
                n += 1
            if n:
                typer.echo(f"[download] Copied {n} wav files from {rid} → {target_dir}")
                count_total += n
                # Don't break; later repos might add more files. If you want first-hit only, uncomment:
                # return True
        except Exception as e:
            typer.echo(f"[download] Repo {rid} failed: {e}")
    return count_total > 0


def http_stream(url: str, chunk=1024 * 1024):
    import requests
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        for b in r.iter_content(chunk_size=chunk):
            if b:
                yield b


def datashare_download_vctk(target_dir: Path) -> bool:
    candidates = [
        "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",
    ]
    _ensure_packages(["requests"])  # for streaming

    import wget

    url = "https://datashare.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip",
    output_path = "data/voices"

    try:
        filename = wget.download(url, out=output_path)
        print(f"\nFile downloaded successfully: {filename}")
    except Exception as e:
        print(f"Error downloading file: {e}")

    for url in candidates:
        try:
            typer.echo(f"[download] Trying Datashare: {url}")
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                for chunk in http_stream(url):
                    tmp.write(chunk)
            tmp_path = Path(tmp.name)

            if url.endswith(".zip"):
                with zipfile.ZipFile(tmp_path, "r") as z:
                    names = z.namelist()
                    wavs = [n for n in names if n.lower().endswith(".wav")]
                    for n in wavs:
                        parts = Path(n).parts
                        spk = next((p for p in parts if re.fullmatch(r"p\d{3}", p.lower())), "unknown")
                        out_dir = target_dir / spk
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with z.open(n) as src, open(out_dir / (Path(n).name), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                tmp_path.unlink(missing_ok=True)
                typer.echo(f"[download] Extracted WAVs to {target_dir}")
                return True
            elif url.endswith(".tar.gz"):
                with tarfile.open(tmp_path, "r:gz") as t:
                    members = [m for m in t.getmembers() if m.name.lower().endswith(".wav")]
                    for m in members:
                        parts = Path(m.name).parts
                        spk = next((p for p in parts if re.fullmatch(r"p\d{3}", p.lower())), "unknown")
                        out_dir = target_dir / spk
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with t.extractfile(m) as src, open(out_dir / (Path(m.name).name), "wb") as dst:
                            shutil.copyfileobj(src, dst)
                tmp_path.unlink(missing_ok=True)
                typer.echo(f"[download] Extracted WAVs to {target_dir}")
                return True
        except Exception as e:
            typer.echo(f"[download] Direct download failed for {url}: {e}")
            continue
    return False


# 2) Seed persona labels into voicebank parquet

def seed_labels_inplace(voicebank: Path, mode: str = "heuristic", out: Optional[Path] = None):
    _ensure_packages(["pandas", "numpy"])
    import pandas as pd, numpy as np

    df = pd.read_parquet(voicebank)
    if mode == "neutral":
        df["text_prompt"] = "neutral timbre, neutral speed, standard accent"
    else:
        TONES = ["warm", "bright", "dark", "crisp", "rounded", "airy", "breathy", "rich", "clear", "mellow"]
        RATES = ["slow", "measured", "moderate", "brisk"]
        GENDERS = ["contralto", "alto", "tenor", "baritone", "bass"]
        ACCENTS = ["UK English", "North American English", "Canadian English", "Irish English", "Scottish English", "Welsh English"]
        def make_label(spk: str) -> str:
            seed = int(re.sub(r"\D", "", spk) or 0)
            rng = np.random.default_rng(seed)
            return f"{rng.choice(TONES)} {rng.choice(GENDERS)}, {rng.choice(ACCENTS)}, {rng.choice(RATES)} pace"
        df["text_prompt"] = [make_label(s) for s in df["speaker_id"]]

    out_path = Path(out) if out else voicebank
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    typer.echo(f"[labels] Wrote labels to {out_path} (mode={mode})")


# 3) Build voicebank (embeddings)

def build_voicebank(input_wavs: Path, out: Path, method: str = "speechbrain"):
    # Prefer project implementation if available
    mod = _try_import("pipelines.build_voicebank") or _try_import("src.pipelines.build_voicebank")
    if mod and hasattr(mod, "main"):
        # Emulate CLI call inside the module
        import argparse
        sys_argv_backup = sys.argv[:]
        try:
            sys.argv = ["build_voicebank.py", "--input_wavs", str(input_wavs), "--out", str(out), "--method", method]
            mod.main()
            return
        finally:
            sys.argv = sys_argv_backup

    # Fallback inline implementation
    if method == "speechbrain":
        _ensure_packages(["speechbrain", "pandas", "numpy", "tqdm"])  
        from speechbrain.pretrained import EncoderClassifier
        import pandas as pd, numpy as np
        from tqdm import tqdm
        enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")
        rows = []
        wavs = list(Path(input_wavs).rglob("*.wav"))
        for w in tqdm(wavs, desc="Embedding"):
            spk = w.parent.name
            emb = enc.encode_batch(str(w)).squeeze().detach().cpu().numpy().astype("float32")
            rows.append({"wav_path": str(w), "speaker_id": spk, "embedding": emb})
        df = pd.DataFrame(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        typer.echo(f"[voicebank] Saved {len(df)} entries → {out}")
    elif method == "resemblyzer":
        _ensure_packages(["resemblyzer", "pandas", "numpy", "tqdm"]) 
        from resemblyzer import VoiceEncoder, preprocess_wav
        import pandas as pd, numpy as np
        from tqdm import tqdm
        enc = VoiceEncoder()
        rows = []
        wavs = list(Path(input_wavs).rglob("*.wav"))
        for w in tqdm(wavs, desc="Embedding"):
            spk = w.parent.name
            wav = preprocess_wav(str(w))
            emb = enc.embed_utterance(wav).astype("float32")
            rows.append({"wav_path": str(w), "speaker_id": spk, "embedding": emb})
        df = pd.DataFrame(rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out)
        typer.echo(f"[voicebank] Saved {len(df)} entries → {out}")
    else:
        raise typer.BadParameter("method must be 'speechbrain' or 'resemblyzer'")


# --- Commands ----------------------------------------------------------------

@app.command()
def download_vctk(out: Path = typer.Option("data/voices", help="Target directory for speaker-folder WAV tree")):
    """Download VCTK via Hugging Face if possible, else from Datashare."""
    out.mkdir(parents=True, exist_ok=True)
    if hf_download_vctk(out):
        typer.echo("[download] Completed via Hugging Face")
        return
    if datashare_download_vctk(out):
        typer.echo("[download] Completed via Datashare")
        return
    typer.echo("[download] All methods failed.")
    raise typer.Exit(2)


@app.command("build-voicebank")
def cmd_build_voicebank(
    input_wavs: Path = typer.Option("data/voices", help="Folder with speaker subdirs and wavs"),
    out: Path = typer.Option("data/voicebank.parquet", help="Output parquet path"),
    method: str = typer.Option("speechbrain", help="speechbrain | resemblyzer"),
):
    build_voicebank(input_wavs, out, method)


@app.command("seed-labels")
def cmd_seed_labels(
    voicebank: Path = typer.Option("data/voicebank.parquet", help="Voicebank parquet produced by build-voicebank"),
    mode: str = typer.Option("heuristic", help="heuristic | neutral"),
    out: Optional[Path] = typer.Option(None, help="Optional output parquet path; defaults to in-place"),
):
    seed_labels_inplace(voicebank, mode, out)


@app.command("train-mapper")
def cmd_train_mapper(config: Path = typer.Option("configs/mapper.yaml", help="Mapper training config")):
    """Train the persona→embedding mapper using the project module."""
    mod = _try_import("t2e_mapper.train") or _try_import("src.t2e_mapper.train")
    if not mod or not hasattr(mod, "main"):
        typer.echo("[train] Could not import src/t2e_mapper/train.py. Ensure project layout is intact.")
        raise typer.Exit(2)
    import argparse
    sys_argv_backup = sys.argv[:]
    try:
        sys.argv = ["train.py", "--config", str(config)]
        mod.main()
    finally:
        sys.argv = sys_argv_backup


@app.command("export-onnx")
def cmd_export_onnx(
    model_path: Path = typer.Option(..., help="Path to mapper_best.pt"),
    out: Path = typer.Option(..., help="Output ONNX path, e.g., artifacts/mapper.onnx"),
    text_dim: int = typer.Option(384),
    spk_dim: int = typer.Option(192),
    hidden: int = typer.Option(512),
    layers: int = typer.Option(2),
):
    mod = _try_import("pipelines.export_onnx") or _try_import("src.pipelines.export_onnx")
    if not mod or not hasattr(mod, "main"):
        typer.echo("[export] Could not import src/pipelines/export_onnx.py")
        raise typer.Exit(2)
    import argparse
    sys_argv_backup = sys.argv[:]
    try:
        sys.argv = [
            "export_onnx.py",
            "--model-path", str(model_path),
            "--text-dim", str(text_dim),
            "--spk-dim", str(spk_dim),
            "--hidden", str(hidden),
            "--layers", str(layers),
            "--out", str(out),
        ]
        mod.main()
    finally:
        sys.argv = sys_argv_backup


@app.command()
def generate(
    persona: str = typer.Option("neutral timbre, neutral speed, standard accent", help="Persona description"),
    text: str = typer.Option(..., help="Script to speak"),
    out: Path = typer.Option(..., help="Output wav path"),
    backend: str = typer.Option("xtts", help="xtts | openvoice | voicecraft | vctk_vits_onnx"),
    mapper_onnx: Path = typer.Option("artifacts/mapper.onnx"),
    text_encoder: str = typer.Option("sentence-transformers/all-MiniLM-L6-v2"),
    tts_config: Path = typer.Option("configs/tts.yaml"),
    reference_wav: Optional[Path] = typer.Option(None, help="Optional reference WAV for backend that supports cloning (e.g., XTTS)"),
):
    mod = _try_import("pipelines.generate_voice") or _try_import("src.pipelines.generate_voice")
    if mod and hasattr(mod, "main"):
        import argparse
        sys_argv_backup = sys.argv[:]
        try:
            sys.argv = [
                "generate_voice.py",
                "--persona", persona,
                "--text", text,
                "--out", str(out),
                "--backend", backend,
                "--mapper-onnx", str(mapper_onnx),
                "--text-encoder", text_encoder,
                "--tts-config", str(tts_config),
            ]
            mod.main()
            return
        finally:
            sys.argv = sys_argv_backup

    # Minimal inline fallback uses XTTS only
    typer.echo("[generate] Fallback path (XTTS only). Consider using src/pipelines/generate_voice.py for full features.")
    try:
        import onnxruntime as ort
        import numpy as np
        from transformers import AutoTokenizer, AutoModel
        from TTS.api import TTS
        import soundfile as sf
    except Exception as e:
        typer.echo(f"[generate] Missing packages for fallback: {e}")
        raise typer.Exit(2)

    tok = AutoTokenizer.from_pretrained(text_encoder)
    mdl = AutoModel.from_pretrained(text_encoder)
    import torch
    with torch.no_grad():
        t = tok(persona, return_tensors="pt", truncation=True)
        e = mdl(**t).last_hidden_state.mean(dim=1).numpy().astype("float32")
    sess = ort.InferenceSession(str(mapper_onnx), providers=["CPUExecutionProvider"])
    spk = sess.run(None, {"text_embed": e})[0].squeeze(0)
    tts = TTS(model_name="coqui/XTTS-v2", progress_bar=False, gpu=False)
    speaker_wav_arg = str(reference_wav) if reference_wav else None
    wav = tts.tts(text=text, speaker_wav=speaker_wav_arg, speaker_embedding=None if speaker_wav_arg else spk.tolist())
    import numpy as np
    wav = (np.asarray(wav, dtype=np.float32) / (abs(np.asarray(wav)).max() + 1e-9) * 0.95)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), wav, 24000)
    typer.echo(f"[generate] Wrote {out}")


# --- Interactive Studio Command ---

@app.command("studio")
def studio(
    backend: str = typer.Option("xtts", help="xtts | openvoice | voicecraft | vctk_vits_onnx"),
    mapper_onnx: Path = typer.Option("artifacts/mapper.onnx"),
    text_encoder: str = typer.Option("sentence-transformers/all-MiniLM-L6-v2"),
    tts_config: Path = typer.Option("configs/tts.yaml"),
    out_dir: Path = typer.Option(Path("examples"), help="Directory to save generated wavs"),
):
    """Interactive CLI for promptable voice generation. No HTTP server required."""
    console = Console()
    console.print(Panel.fit("[bold magenta]Prompt2Voice Studio[/bold magenta] — interactive mode", border_style="magenta"))

    # Lazy imports inside studio to avoid overhead for other commands
    try:
        import onnxruntime as ort
        import numpy as np
        from transformers import AutoTokenizer, AutoModel
        from TTS.api import TTS
        import soundfile as sf
        import yaml
        import torch
    except Exception as e:
        console.print(f"[red]Missing packages for studio:[/red] {e}")
        raise typer.Exit(2)

    # Load text encoder and mapper session
    tok = AutoTokenizer.from_pretrained(text_encoder)
    txt_model = AutoModel.from_pretrained(text_encoder)
    sess = None
    if backend != "vctk_vits_onnx":
        # mapper only needed when not using pure speaker-id backends
        if not Path(mapper_onnx).exists():
            console.print(f"[yellow]Mapper ONNX not found at {mapper_onnx}. Persona control will be limited.[/yellow]")
        else:
            sess = ort.InferenceSession(str(mapper_onnx), providers=["CPUExecutionProvider"])

    # Load backend runtime (XTTS for now)
    if backend == "xtts":
        tts = TTS(model_name="coqui/XTTS-v2", progress_bar=False, gpu=False)
        sample_rate = 24000
    else:
        console.print("[red]Only 'xtts' is implemented in the interactive studio right now.[/red]")
        raise typer.Exit(2)

    # Session state (persistent)
    prof = load_profile()
    persona = prof.get("persona", "warm contralto, Canadian English, cheerful, ~170 wpm")
    reference_wav: Optional[Path] = Path(prof["reference_wav"]) if prof.get("reference_wav") else None
    out_dir = Path(prof.get("out_dir", out_dir))
    backend = prof.get("backend", backend)
    out_dir.mkdir(parents=True, exist_ok=True)

    def persona_to_embed(p_txt: str):
        if sess is None:
            return None
        with torch.no_grad():
            t = tok(p_txt, return_tensors="pt", truncation=True)
            e = txt_model(**t).last_hidden_state.mean(dim=1).numpy().astype("float32")
        spk = sess.run(None, {"text_embed": e})[0].squeeze(0)
        return spk

    def synthesize(prompt_text: str, filename: Optional[str] = None):
        spk = persona_to_embed(persona)
        speaker_wav_arg = str(reference_wav) if reference_wav else None
        wav = tts.tts(
            text=prompt_text,
            speaker_wav=speaker_wav_arg,
            speaker_embedding=None if speaker_wav_arg else (spk.tolist() if spk is not None else None),
        )
        import numpy as np
        wav = np.asarray(wav, dtype=np.float32)
        wav = (wav / (np.max(np.abs(wav)) + 1e-9)) * 0.95
        fname = filename or (prompt_text[:24].strip().replace(" ", "_") or "sample") + ".wav"
        out_path = out_dir / fname
        sf.write(str(out_path), wav, sample_rate)
        console.print(f"[green]Saved[/green] {out_path}")
        return out_path

    def persist():
        save_profile({
            "persona": persona,
            "reference_wav": str(reference_wav) if reference_wav else None,
            "out_dir": str(out_dir),
            "backend": backend,
        })

    # REPL loop (dot-commands + comments)
    def print_session():
        table = Table(title="Session", box=box.SIMPLE_HEAVY)
        table.add_column("Setting", style="bold cyan")
        table.add_column("Value")
        table.add_row("Backend", backend)
        table.add_row("Persona", persona)
        table.add_row("Reference WAV", str(reference_wav) if reference_wav else "(none)")
        table.add_row("Output dir", str(out_dir))
        console.print(table)

    def print_help():
        console.print(Panel.fit(
            """
[b]Studio dot-commands[/b]
  .help                       show this help
  .persona <text>             set persona text
  .persona-file <path>        load persona text from file
  .ref <path|clear>           set or clear reference WAV
  .out <dir>                  change output directory
  .prompt <text>              synthesize immediately from text
  .prompt-file <path>         load prompt text from file and synthesize
  .gen [--persona-file p] [--prompt-file f] [--filename name.wav]
                              guided or file-driven generation and save
  .save                       save current session to ~/.p2v_profile.yaml
  .load                       load session from ~/.p2v_profile.yaml
  .quit / .exit               exit studio

[dim]Lines starting with #[/dim] are treated as comments and ignored.
            """.strip(), border_style="cyan"))

    print_session()
    print_help()

    while True:
        line = Prompt.ask("»", default="").strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if line.startswith("."):
            parts = line.split()
            cmd = parts[0].lower()
            args = parts[1:]

            if cmd in (".quit", ".exit"):
                console.print("Goodbye!")
                break
            elif cmd == ".help":
                print_help();
                continue
            elif cmd == ".save":
                persist(); console.print(f"[green]Saved profile[/green] → {PROFILE_PATH}");
                continue
            elif cmd == ".load":
                p = load_profile();
                if p:
                    persona = p.get("persona", persona)
                    reference_wav = Path(p["reference_wav"]) if p.get("reference_wav") else None
                    out_dir = Path(p.get("out_dir", out_dir)); out_dir.mkdir(parents=True, exist_ok=True)
                    backend = p.get("backend", backend)
                    console.print("[green]Profile loaded.[/green]")
                    print_session()
                else:
                    console.print("[yellow]No profile found to load.[/yellow]")
                continue
            elif cmd == ".persona":
                new_text = " ".join(args) if args else Prompt.ask("Enter new persona", default=persona)
                persona = new_text; persist(); print_session();
                continue
            elif cmd == ".persona-file":
                if not args:
                    console.print("[yellow]Usage: .persona-file <path>[/yellow]"); continue
                pth = Path(args[0])
                if not pth.exists():
                    console.print(f"[red]File not found:[/red] {pth}"); continue
                persona = pth.read_text().strip(); persist(); print_session();
                continue
            elif cmd == ".ref":
                val = (" ".join(args)).strip() if args else Prompt.ask("Path to reference WAV (or 'clear')", default="")
                if val.lower() in ("clear", "none", ""):
                    reference_wav = None; console.print("[yellow]Reference cleared[/yellow]")
                else:
                    p = Path(val)
                    if not p.exists(): console.print(f"[red]File not found:[/red] {p}")
                    else:
                        reference_wav = p; console.print(f"[green]Reference set:[/green] {p}")
                persist(); print_session();
                continue
            elif cmd == ".out":
                d = Path(" ".join(args)) if args else Path(Prompt.ask("New output directory", default=str(out_dir)))
                d.mkdir(parents=True, exist_ok=True); out_dir = d; persist(); print_session();
                continue
            elif cmd == ".prompt":
                text_in = " ".join(args) if args else Prompt.ask("Enter prompt text to speak")
                synthesize(text_in); continue
            elif cmd == ".prompt-file":
                if not args:
                    console.print("[yellow]Usage: .prompt-file <path>[/yellow]"); continue
                pth = Path(args[0])
                if not pth.exists(): console.print(f"[red]File not found:[/red] {pth}"); continue
                synthesize(pth.read_text().strip()); continue
            elif cmd == ".gen":
                # simple flag parser: --persona-file, --prompt-file, --filename
                pf = None; tf = None; fname = None
                i = 0
                while i < len(args):
                    if args[i] == "--persona-file" and i+1 < len(args):
                        pf = args[i+1]; i += 2; continue
                    if args[i] == "--prompt-file" and i+1 < len(args):
                        tf = args[i+1]; i += 2; continue
                    if args[i] in ("--filename", "-o") and i+1 < len(args):
                        fname = args[i+1]; i += 2; continue
                    i += 1
                if pf:
                    pth = Path(pf); 
                    if not pth.exists(): console.print(f"[red]Persona file not found:[/red] {pth}"); continue
                    persona = pth.read_text().strip(); persist()
                if tf:
                    pth = Path(tf); 
                    if not pth.exists(): console.print(f"[red]Prompt file not found:[/red] {pth}"); continue
                    prompt_text = pth.read_text().strip()
                else:
                    prompt_text = Prompt.ask("Enter prompt text to speak")
                synthesize(prompt_text, filename=fname)
                continue
            else:
                console.print(f"[red]Unknown command:[/red] {cmd}. Type .help for options.")
                continue

        # Bare line = treat as prompt text
        synthesize(line)


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    mod = _try_import("server.app") or _try_import("src.server.app")
    if not mod:
        typer.echo("[serve] Could not import src/server/app.py")
        raise typer.Exit(2)
    try:
        import uvicorn
    except Exception:
        typer.echo("[serve] Missing uvicorn. pip install uvicorn")
        raise typer.Exit(2)
    uvicorn.run("server.app:app", host=host, port=port, reload=False)


# --- Run-all pipeline command ---
@app.command("run-all")
def run_all(
    # Data locations
    voices_dir: Path = typer.Option("data/voices", help="Where VCTK wavs will live (speaker folders)"),
    voicebank_path: Path = typer.Option("data/voicebank.parquet", help="Parquet with embeddings"),
    # Labeling
    label_mode: str = typer.Option("heuristic", help="heuristic | neutral"),
    overwrite_labels: bool = typer.Option(False, help="Force re-label even if text_prompt exists"),
    # Training / export
    mapper_config: Path = typer.Option("configs/mapper.yaml", help="Mapper train config"),
    mapper_ckpt: Path = typer.Option("artifacts/mapper_best.pt", help="Trained mapper checkpoint path"),
    mapper_onnx: Path = typer.Option("artifacts/mapper.onnx", help="Exported ONNX mapper path"),
    # Optional generation (runs only if persona+text+out given)
    persona: str = typer.Option("", help="If provided with --text/--out, will also generate a sample"),
    text: str = typer.Option("", help="Text to synthesize if persona is given"),
    out: Optional[Path] = typer.Option(None, help="Output wav path for optional generation step"),
    backend: str = typer.Option("xtts", help="xtts | openvoice | voicecraft | vctk_vits_onnx"),
    text_encoder: str = typer.Option("sentence-transformers/all-MiniLM-L6-v2"),
    tts_config: Path = typer.Option("configs/tts.yaml"),
    # Controls
    skip_download: bool = typer.Option(False, help="Skip dataset download step"),
    skip_generate: bool = typer.Option(False, help="Skip optional generation step even if persona/text/out set"),
):
    """Run only the necessary pipeline steps end-to-end, skipping work that is already done.

    Steps (conditionally executed): download → build-voicebank → seed-labels → train → export → [generate].
    """
    # 0) Ensure basic dirs
    voices_dir.mkdir(parents=True, exist_ok=True)
    mapper_onnx.parent.mkdir(parents=True, exist_ok=True)
    mapper_ckpt.parent.mkdir(parents=True, exist_ok=True)

    def _has_wavs(p: Path) -> bool:
        try:
            next(p.rglob("*.wav"))
            return True
        except StopIteration:
            return False

    # 1) Download if needed
    if not skip_download and not _has_wavs(voices_dir):
        typer.echo("[run-all] No wavs found; downloading VCTK…")
        download_vctk(voices_dir)
    else:
        typer.echo("[run-all] Dataset present or download skipped.")

    # 2) Build voicebank if missing
    if not voicebank_path.exists():
        typer.echo("[run-all] Building voicebank…")
        cmd_build_voicebank(voices_dir, voicebank_path, "speechbrain")
    else:
        typer.echo("[run-all] Voicebank already exists; skipping build.")

    # 3) Seed labels if needed
    need_labels = True
    if voicebank_path.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(voicebank_path)
            need_labels = overwrite_labels or ("text_prompt" not in df.columns) or df["text_prompt"].isna().all()
        except Exception:
            need_labels = True
    if need_labels:
        typer.echo(f"[run-all] Seeding labels ({label_mode})…")
        cmd_seed_labels(voicebank=voicebank_path, mode=label_mode, out=None)
    else:
        typer.echo("[run-all] Labels already present; skipping.")

    # 4) Train mapper if checkpoint missing
    if not mapper_ckpt.exists():
        typer.echo("[run-all] Training mapper…")
        cmd_train_mapper(config=mapper_config)
    else:
        typer.echo("[run-all] Mapper checkpoint exists; skipping train.")

    # 5) Export ONNX if missing
    if not mapper_onnx.exists():
        typer.echo("[run-all] Exporting mapper to ONNX…")
        cmd_export_onnx(model_path=mapper_ckpt, out=mapper_onnx)
    else:
        typer.echo("[run-all] ONNX mapper exists; skipping export.")

    # 6) Optional generation
    if (persona and text and out) and not skip_generate:
        typer.echo("[run-all] Generating sample audio…")
        generate(
            persona=persona,
            text=text,
            out=out,
            backend=backend,
            mapper_onnx=mapper_onnx,
            text_encoder=text_encoder,
            tts_config=tts_config,
        )
    else:
        typer.echo("[run-all] Generation step skipped (provide --persona --text --out to enable).")

@app.command()
def quickstart():
    typer.echo(
        """
Quickstart:
  1) .venv/bin/python3 run_p2v_lab.py download-vctk --out data/voices
  2) .venv/bin/python3 run_p2v_lab.py build-voicebank --input-wavs data/voices --out data/voicebank.parquet
  3) .venv/bin/python3 run_p2v_lab.py seed-labels --voicebank data/voicebank.parquet --mode heuristic
  4) .venv/bin/python3 run_p2v_lab.py train-mapper --config configs/mapper.yaml
  5) .venv/bin/python3 run_p2v_lab.py export-onnx --model-path artifacts/mapper_best.pt --out artifacts/mapper.onnx
  6) .venv/bin/python3 run_p2v_lab.py generate --persona "warm contralto, Canadian English, cheerful, ~170 wpm" --text "Welcome to Prompt2Voice." --out examples/avery.wav --backend xtts
  7) .venv/bin/python3 run_p2v_lab.py serve --host 0.0.0.0 --port 8000
  8) .venv/bin/python3 run_p2v_lab.py studio
  9) .venv/bin/python3 run_p2v_lab.py help
        """.strip()
    )


# --- CLI Help Command ---

@app.command("help")
def cli_help():
    console = Console()
    table = Table(title="Prompt2Voice CLI", box=box.SIMPLE_HEAVY)
    table.add_column("Command", style="bold cyan")
    table.add_column("Description")
    table.add_row("download-vctk", "Download the VCTK dataset (HF first, fallback to Datashare)")
    table.add_row("build-voicebank", "Extract speaker embeddings into a parquet voicebank")
    table.add_row("seed-labels", "Add heuristic or neutral persona labels to the voicebank")
    table.add_row("train-mapper", "Train persona→speaker/style mapper")
    table.add_row("export-onnx", "Export trained mapper to ONNX")
    table.add_row("generate", "Synthesize speech from persona or reference wav")
    table.add_row("studio", "Interactive promptable CLI (REPL)")
    table.add_row("serve", "Run FastAPI HTTP server")
    table.add_row("run-all", "Run necessary steps end-to-end, skipping existing artifacts")
    table.add_row("quickstart", "Print a guided setup flow")
    console.print(table)

    console.print(Panel.fit(
        """
[b]Studio dot-commands[/b]
  .help                       show this help
  .persona <text>             set persona text
  .persona-file <path>        load persona text from file
  .ref <path|clear>           set or clear reference WAV
  .out <dir>                  change output directory
  .prompt <text>              synthesize immediately from text
  .prompt-file <path>         load prompt text from file and synthesize
  .gen [--persona-file p] [--prompt-file f] [--filename name.wav]
                              guided or file-driven generation and save
  .save                       save current session to ~/.p2v_profile.yaml
  .load                       load session from ~/.p2v_profile.yaml
  .quit / .exit               exit studio

[dim]Lines starting with #[/dim] are treated as comments and ignored.
        """.strip(), border_style="cyan"))



def main():
    app()

if __name__ == "__main__":
    main()
