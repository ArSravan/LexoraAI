"""What a ONE-PROCESS deployment needs besides the application itself (Streamlit Community Cloud runs a single Streamlit file).

Locally the API (FastAPI) and the UI (Streamlit) are two processes started by ``run.py``. On Community Cloud there is one
process, so the API is started on a background thread of the same process, on localhost, and the UI talks to it exactly as
before. The rest of this module prepares that process: it reads the host's secrets into the environment, chooses defaults
that suit a small ephemeral machine, warms the embedding cache from a file that is part of the repository, and loads the
public sample documents into a ready-made demo case, so that a visitor can ask a question at once.

Nothing here is used by a normal local run.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Mapping, MutableMapping

import requests

ROOT = Path(__file__).resolve().parents[1]
SEED_FILE = ROOT / "deploy_seed" / "embeddings.sqlite"
SAMPLE_DIR = ROOT / "sample_docs"
DEMO_TITLE = "Demo: EU data-protection law"
DEMO_DESCRIPTION = "The GDPR, the ePrivacy Directive and the Data Act (public texts), loaded when the demo started."

_lock = threading.Lock()
_server = None                                   # the uvicorn.Server running on a thread of this process, if we started one


def sqlite_shim() -> bool:
    """Old Debian images ship a SQLite that ChromaDB refuses (it needs 3.35 or newer). If that is the case and the optional
    package ``pysqlite3-binary`` is installed, use it instead. True if the swap was made."""
    import sqlite3
    if sqlite3.sqlite_version_info >= (3, 35, 0):
        return False
    try:
        import pysqlite3
    except ImportError:
        return False
    sys.modules["sqlite3"] = pysqlite3
    return True


def apply_secrets(secrets: Mapping, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Copy the ``LEXORA_*`` entries of the host's secrets into the environment (a variable that is already set wins).
    Returns the NAMES that were applied, never the values."""
    environ = os.environ if environ is None else environ
    applied = []
    for key, value in dict(secrets).items():
        name = str(key).upper()
        if name.startswith("LEXORA_") and isinstance(value, (str, int, float, bool)) and name not in environ:
            environ[name] = str(value)
            applied.append(name)
    return applied


def cloud_defaults(environ: MutableMapping[str, str] | None = None, port: int = 8000) -> None:
    """Defaults for a small, ephemeral, public machine. Anything the host's secrets already set is kept."""
    environ = os.environ if environ is None else environ
    environ.setdefault("LEXORA_CLOUD_DEMO", "true")
    environ.setdefault("LEXORA_STORAGE_DIR", str(Path(tempfile.gettempdir()) / "lexora-storage"))
    environ.setdefault("LEXORA_MAX_UPLOAD_MB", "10")
    environ.setdefault("LEXORA_API_URL", f"http://127.0.0.1:{port}")
    if environ.get("LEXORA_LLM_API_KEY") and not environ.get("LEXORA_LLM_PROVIDER"):
        environ["LEXORA_LLM_PROVIDER"] = "openai"           # a key means a hosted model: no Ollama exists on the host
    from config import get_settings
    get_settings.cache_clear()                              # the settings are read once; read them again with these values


def _healthy(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/api/health", timeout=1).ok
    except requests.RequestException:
        return False


def start_api(port: int = 8000, wait: float = 30.0) -> bool:
    """Run the API on a background thread of this process. Idempotent: a second call, or an API that already answers on the
    port, is a no-op. True when the API answers."""
    global _server
    with _lock:
        if _server is None and not _healthy(port):
            import uvicorn
            from api.app import create_app
            _server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
            threading.Thread(target=_server.run, daemon=True, name="lexora-api").start()
    deadline = time.time() + wait
    while time.time() < deadline:
        if _healthy(port):
            return True
        time.sleep(0.2)
    return False


def stop_api() -> None:
    """For tests: ask the API thread to stop and forget it."""
    global _server
    with _lock:
        if _server is not None:
            _server.should_exit = True
            _server = None


def seed_embedding_cache(seed: Path = SEED_FILE, storage: Path | None = None) -> bool:
    """Put the pre-computed embeddings of the sample documents where the application looks for its embedding cache, so that
    indexing them does not run the embedding model. Never overwrites an existing cache. True if the file was copied."""
    if storage is None:
        from config import get_settings
        storage = get_settings().storage_dir
    dest = Path(storage) / "cache" / "embeddings.sqlite"
    if dest.exists() or not Path(seed).is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(seed, dest)
    return True


def ensure_demo_case(api_base: str, sample_dir: Path = SAMPLE_DIR, http=requests) -> dict:
    """Make sure the demo case exists and holds every PDF of ``sample_dir``; upload what is missing (indexing runs in the
    background on the API's own job threads). Idempotent. ``api_base`` is like ``http://127.0.0.1:8000``."""
    base = api_base.rstrip("/") + "/api"
    cases = http.get(f"{base}/cases", timeout=30).json()
    case = next((c for c in cases if c["title"] == DEMO_TITLE), None)
    if case is None:
        case = http.post(f"{base}/cases", json={"title": DEMO_TITLE, "description": DEMO_DESCRIPTION}, timeout=30).json()
    have = {d["filename"] for d in http.get(f"{base}/cases/{case['id']}/documents", timeout=30).json()}
    uploaded, jobs = [], []
    for pdf in sorted(Path(sample_dir).glob("*.pdf")):
        if pdf.name in have:
            continue
        with open(pdf, "rb") as f:
            r = http.post(f"{base}/cases/{case['id']}/documents", files={"file": (pdf.name, f, "application/pdf")}, timeout=120)
        if r.ok:
            uploaded.append(pdf.name)
            jobs.append(r.json()["job_id"])
    return {"case_id": case["id"], "uploaded": uploaded, "jobs": jobs}
