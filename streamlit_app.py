"""Entry point for Streamlit Community Cloud:   streamlit run streamlit_app.py

Community Cloud runs ONE Streamlit file, so this file starts the API inside the same process (on a background thread, on
localhost), prepares a demo case with the public sample documents, and then runs the normal application (app.py). Locally you
do not need it: ``python run.py`` starts the API and the UI as two processes. Secrets (the API key of the hosted model) come
from the host's Secrets field, never from the repository; see docs/DEPLOYMENT.md.
"""
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from services import cloud  # noqa: E402

cloud.sqlite_shim()                                       # before anything imports chromadb
try:
    _secrets = dict(st.secrets)                           # no secrets file (a local run) is not an error
except Exception:                                         # noqa: BLE001 - st.secrets raises when nothing is configured
    _secrets = {}
cloud.apply_secrets(_secrets)
cloud.cloud_defaults()


@st.cache_resource(show_spinner=False)                    # once per server process, not once per visitor
def _boot() -> dict:
    info = {"api": cloud.start_api(), "seeded": False, "demo": None, "error": ""}
    try:
        info["seeded"] = cloud.seed_embedding_cache()
        if info["api"]:
            import os
            info["demo"] = cloud.ensure_demo_case(os.environ["LEXORA_API_URL"])
    except Exception as e:                                # noqa: BLE001 - the app must still open and say what failed
        info["error"] = f"{type(e).__name__}: {e}"
    return info


_boot()
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
