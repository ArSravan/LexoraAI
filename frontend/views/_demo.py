"""The public deployment prepares a demo case when it starts; this shows how far it is and reloads the page when it is done."""
from __future__ import annotations

import streamlit as st

from frontend import api, ui


@st.fragment(run_every=4)
def progress() -> None:
    try:
        case = next((c for c in api.get("/cases") if c["title"] == ui.DEMO_TITLE), None)
        docs = api.get(f"/cases/{case['id']}/documents") if case else []
    except api.ApiError:
        return
    done, total, message = ui.demo_progress(docs)
    if total and done == total:
        if st.session_state.pop("demo_loading", False):
            st.rerun()                                     # the documents just became ready: refresh the whole page once
        return
    st.session_state["demo_loading"] = True
    st.progress(done / total if total else 0.0, message)
