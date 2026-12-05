"""Settings: what the application is running with and which environment variable changes each value (read-only)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import api, theme, ui


def render() -> None:
    st.markdown(theme.hero("Settings", "The configuration the API is running with. Secrets are never shown.", "System"),
                unsafe_allow_html=True)
    st.caption("Read-only. Change a value with an environment variable or in the `.env` file (see `.env.example`) and restart. "
               "Changing the chunk size, the embedding model or the OCR settings needs a re-index of the documents.")
    try:
        rows = api.get("/settings")
    except api.ApiError as e:
        st.error(str(e))
        return
    for group, items in ui.settings_groups(rows).items():
        st.subheader(group)
        st.dataframe(pd.DataFrame(items), hide_index=True, use_container_width=True)
    hosted = ui.is_hosted(api.get("/status")["ollama"])
    if st.button("Test the model connection" if hosted else "Test the Ollama connection"):
        o = api.get("/status")["ollama"]
        if hosted:
            if o["connected"]:
                st.success(f"Connected to {o['host']}; model {o['model']} {'is' if o['model_available'] else 'is not'} listed.")
            else:
                st.error(o.get("error") or f"Cannot reach {o['host']}.")
        elif o["connected"]:
            st.success(f"Connected to Ollama {o['version']}; models: {', '.join(o['models']) or 'none'}")
            if not o["model_available"]:
                st.warning(f"The selected model '{o['model']}' is not pulled. Run `ollama pull {o['model']}`.")
        else:
            st.error("Cannot reach Ollama. Start it with `ollama serve`.")
    st.info(("Privacy: documents and embeddings stay on the server, but each question and the passages retrieved for it are sent to "
             "the hosted model provider. " if hosted else
             "Privacy: documents, embeddings and prompts stay on this machine. ")
            + "Text inside an uploaded PDF is treated as untrusted data and is never followed as an instruction.")
