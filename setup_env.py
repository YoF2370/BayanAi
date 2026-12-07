#!/usr/bin/env python3
"""
Cross-platform first-run bootstrap for BayanAi.

Creates .venv, installs requirements, downloads Piper voices + Vosk model,
checks/pulls Ollama models. Idempotent — safe to re-run.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
SETUP_MARKER = ROOT / ".setup_complete"
SETUP_VERSION = "1"

PIPER_VOICES_DIR = ROOT / "piper_voices"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
PIPER_VOICES = [
    {
        "name": "en_US-lessac-medium",
        "onnx": f"{PIPER_BASE}/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "json": f"{PIPER_BASE}/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    },
    {
        "name": "ar_JO-kareem-medium",
        "onnx": f"{PIPER_BASE}/ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx",
        "json": f"{PIPER_BASE}/ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx.json",
    },
]

VOSK_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOSK_DIR = ROOT / "model"

KOKORO_ONNX = ROOT / "kokoro-v1.0.onnx"
KOKORO_VOICES = ROOT / "voices-v1.0.bin"
# Official kokoro-onnx release assets
KOKORO_ONNX_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

OLLAMA_MODELS = ("qwen2.5:3b", "moondream")

# Llama.cpp GGUF models for local inference
LLAMA_CPP_MODELS_DIR = ROOT / "models"
LLAMA_CPP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# LFM3-Omni-2B (2.17B omni model, not gated — no HF token needed)
# Recommended for BayanAi: smaller, faster, Arabic + multilingual
LFM3_OMNI_PATH = LLAMA_CPP_MODELS_DIR / "lfm3-omni-2b-q4_k_m.gguf"
LFM3_OMNI_URL = (
    "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/"
    "LFM3-Omni-2B-Q4_K_M.gguf"
)

# LFM-3B (3B, gated on HuggingFace — requires HF token with license acceptance)
LFM_GGUF_PATH = LLAMA_CPP_MODELS_DIR / "lfm-3b-q4_k_m.gguf"
LFM_GGUF_URL = (
    "https://huggingface.co/liquid-ai/LFM-3B-GGUF/resolve/main/"
    "lfm-3b-q4_k_m.gguf"
)


def log(msg: str) -> None:
    print(f"[setup] {msg}", flush=True)


def venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def venv_pip() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "pip.exe"
    return VENV_DIR / "bin" / "pip"


def ensure_venv() -> Path:
    py = venv_python()
    if py.is_file():
        log(f"Using existing venv: {VENV_DIR}")
        return py

    log(f"Creating virtual environment at {VENV_DIR} ...")
    subprocess.check_call([sys.executable, "-m", "venv", str(VENV_DIR)])
    if not py.is_file():
        raise RuntimeError(f"venv created but interpreter missing: {py}")
    return py


def pip_install(py: Path) -> None:
    if not REQUIREMENTS.is_file():
        raise FileNotFoundError(f"Missing {REQUIREMENTS}")

    log("Upgrading pip ...")
    subprocess.check_call([str(py), "-m", "pip", "install", "--upgrade", "pip"])

    log(f"Installing dependencies from {REQUIREMENTS.name} ...")
    subprocess.check_call(
        [str(py), "-m", "pip", "install", "-r", str(REQUIREMENTS)]
    )


def download_file(
    url: str,
    dest: Path,
    label: str | None = None,
    *,
    min_size: int = 0,
    magic: bytes | None = None,
    require_binary: bool = False,
    token: str | None = None,
) -> None:
    """
    Download url to dest with integrity validation.

    min_size: reject files smaller than this (bytes).
    magic: required first bytes of the file (e.g. b"GGUF" for GGUF models).
    require_binary: refuse HTML responses (catches auth/404 error pages).
    token: optional Bearer token (HuggingFace) sent as an Authorization header.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = label or dest.name

    def _validate(path: Path, content_type: str | None = None) -> str | None:
        """Return an error message if the file is invalid, else None."""
        if not path.is_file():
            return "missing file"
        size = path.stat().st_size
        if min_size and size < min_size:
            return f"too small ({size} bytes, expected > {min_size} bytes)"
        if require_binary and content_type and "text/html" in content_type.lower():
            return f"downloaded HTML page instead of a binary file ({content_type})"
        if magic:
            with open(path, "rb") as f:
                if f.read(len(magic)) != magic:
                    return f"bad file magic (expected {magic!r})"
        return None

    # Re-validate files already on disk (catches partial/corrupt leftovers)
    if dest.is_file():
        err = _validate(dest)
        if err is None:
            log(f"Already present: {name}")
            return
        log(f"Existing file {name} failed validation ({err}); re-downloading ...")
        dest.unlink()

    log(f"Downloading {name} ...")
    tmp = dest.with_suffix(dest.suffix + ".partial")
    content_type = None
    try:
        headers = {"User-Agent": "BayanAi-setup/1.0"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
            content_type = resp.headers.get("Content-Type")
            if require_binary and content_type and "text/html" in content_type.lower():
                raise RuntimeError(
                    f"server returned HTML ({content_type}) instead of a binary file "
                    f"(check network / HuggingFace access — you may need --hf-token)"
                )
            total = resp.headers.get("Content-Length")
            total_i = int(total) if total and total.isdigit() else None
            done = 0
            chunk = 1024 * 256
            last_pct = -1
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                out.write(data)
                done += len(data)
                if total_i:
                    pct = int(done * 100 / total_i)
                    if pct >= last_pct + 10:
                        log(f"  {name}: {pct}%")
                        last_pct = pct
        tmp.replace(dest)
        err = _validate(dest, content_type)
        if err:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded {name} failed validation: {err}")
        log(f"Saved {name} ({dest.stat().st_size // (1024 * 1024)} MB)")
    except urllib.error.HTTPError as e:
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
        body = ""
        try:
            body = e.read(300).decode("utf-8", "replace")
        except Exception:
            pass
        raise RuntimeError(
            f"HTTP {e.code} downloading {name}: {e.reason}. {body.strip()}"
        )
    except Exception:
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
        raise


def download_piper_voices() -> None:
    PIPER_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    for voice in PIPER_VOICES:
        onnx_path = PIPER_VOICES_DIR / f"{voice['name']}.onnx"
        json_path = PIPER_VOICES_DIR / f"{voice['name']}.onnx.json"
        download_file(voice["onnx"], onnx_path, f"{voice['name']}.onnx")
        download_file(voice["json"], json_path, f"{voice['name']}.onnx.json")


def download_vosk_model() -> None:
    # Valid Vosk tree has am/ and graph/ under model/
    if (VOSK_DIR / "am").is_dir() and (VOSK_DIR / "graph").is_dir():
        log("Vosk model already present at model/")
        return

    log("Downloading Vosk English model (fallback STT) ...")
    with tempfile.TemporaryDirectory(prefix="bayan_vosk_") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "vosk.zip"
        download_file(VOSK_URL, zip_path, "vosk-model-small-en-us-0.15.zip")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        extracted = None
        for child in tmp_path.iterdir():
            if child.is_dir() and child.name.startswith("vosk-model"):
                extracted = child
                break
        if extracted is None:
            raise RuntimeError("Vosk zip extracted but model folder not found")

        if VOSK_DIR.exists():
            shutil.rmtree(VOSK_DIR)
        shutil.move(str(extracted), str(VOSK_DIR))
    log("Vosk model ready at model/")


def download_kokoro() -> None:
    download_file(KOKORO_ONNX_URL, KOKORO_ONNX, "kokoro-v1.0.onnx")
    download_file(KOKORO_VOICES_URL, KOKORO_VOICES, "voices-v1.0.bin")


def which(cmd: str) -> str | None:
    return shutil.which(cmd)


def ensure_ollama() -> None:
    ollama = which("ollama")
    if not ollama:
        log("Ollama not found on PATH.")
        log("  Install from https://ollama.com then re-run setup, or pull models manually:")
        for m in OLLAMA_MODELS:
            log(f"    ollama pull {m}")
        return

    log(f"Found Ollama: {ollama}")
    # Ensure daemon can be reached; ignore failures (user may start later)
    try:
        subprocess.run(
            [ollama, "list"],
            check=False,
            capture_output=True,
            timeout=30,
        )
    except Exception as e:
        log(f"Could not query Ollama ({e}). Start the Ollama app/service before running Bayan.")
        return

    for model in OLLAMA_MODELS:
        log(f"Pulling Ollama model '{model}' (skips if already present) ...")
        try:
            subprocess.check_call([ollama, "pull", model])
        except subprocess.CalledProcessError as e:
            log(f"Warning: failed to pull {model}: {e}")


def ensure_config() -> None:
    config = ROOT / "config.json"
    example = ROOT / "config.example.json"
    if not config.is_file() and example.is_file():
        log("Creating config.json from config.example.json")
        shutil.copy(example, config)


def write_marker() -> None:
    payload = {
        "version": SETUP_VERSION,
        "python": str(venv_python()),
        "platform": platform.platform(),
    }
    SETUP_MARKER.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def marker_ok() -> bool:
    if not SETUP_MARKER.is_file():
        return False
    try:
        data = json.loads(SETUP_MARKER.read_text(encoding="utf-8"))
        return data.get("version") == SETUP_VERSION and venv_python().is_file()
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BayanAi environment setup")
    p.add_argument(
        "--with-kokoro",
        action="store_true",
        help="Also download Kokoro TTS model files (~338 MB)",
    )
    p.add_argument(
        "--skip-ollama",
        action="store_true",
        help="Skip Ollama presence check and model pulls",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-run pip install even if setup marker exists",
    )
    p.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN", ""),
        help="HuggingFace Bearer token for gated models (e.g. LFM-3B GGUF). "
             "Also reads from HF_TOKEN env var.",
    )
    return p.parse_args()


def main() -> int:
    os.chdir(ROOT)
    args = parse_args()

    log(f"Project root: {ROOT}")
    log(f"Platform: {platform.system()} {platform.machine()}")

    if sys.version_info < (3, 10):
        log(f"ERROR: Python 3.10+ required (found {sys.version})")
        return 1

    ensure_config()
    py = ensure_venv()

    need_pip = args.force or not marker_ok()
    if need_pip:
        pip_install(py)
    else:
        log("Dependencies already installed (use --force to reinstall)")

    download_piper_voices()
    download_vosk_model()

    if args.with_kokoro:
        download_kokoro()
    else:
        if not KOKORO_ONNX.is_file():
            log("Skipping Kokoro download (default TTS is Piper). Use --with-kokoro if needed.")

    if not args.skip_ollama:
        ensure_ollama()

    # Download Llama.cpp GGUF model if using llamacpp backend
    try:
        import json as _json
        _cfg_path = ROOT / "config.json"
        if _cfg_path.is_file():
            _cfg = _json.loads(_cfg_path.read_text(encoding="utf-8"))
            if _cfg.get("llm_backend", "ollama") == "llamacpp":
                model_path = _cfg.get("llamacpp_model_path", "")
                hf_token = args.hf_token or None

                # Pick the right GGUF URL based on configured model path
                if "lfm3-omni" in model_path:
                    download_file(
                        LFM3_OMNI_URL,
                        LLAMA_CPP_MODELS_DIR / "lfm3-omni-2b-q4_k_m.gguf",
                        "LFM3-Omni-2B-Q4_K_M.gguf",
                        min_size=1024 * 1024,
                        magic=b"GGUF",
                        require_binary=True,
                    )
                    log(f"  -> Set config.json 'llamacpp_model_path' to: {LLAMA_CPP_MODELS_DIR / 'lfm3-omni-2b-q4_k_m.gguf'}")
                elif "lfm-3b" in model_path:
                    download_file(
                        LFM_GGUF_URL,
                        LFM_GGUF_PATH,
                        "lfm-3b-q4_k_m.gguf",
                        min_size=1024 * 1024,
                        magic=b"GGUF",
                        require_binary=True,
                        token=hf_token,
                    )
                    log(f"  -> LFM-3B is gated. If download fails, get a token at https://huggingface.co/settings/tokens")
                    log(f"     and pass it:  python setup_env.py --hf-token <TOKEN>")
                else:
                    log(f"  -> Unknown llamacpp model path in config: {model_path}")
                    log(f"     Set 'llamacpp_model_path' to a GGUF file and re-run setup.")
    except Exception as _e:
        log(f"GGUF download skipped/failed: {_e}")
        log(f"  -> To use llamacpp, download the GGUF model manually to your models/ folder")
        log(f"     -> Otherwise set config.json 'llm_backend' to 'ollama' (Ollama models are already pulled).")

    write_marker()
    log("Setup complete.")
    log(f"Launch with: {venv_python()} main.py --gui")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[setup] Interrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as e:
        print(f"[setup] ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
