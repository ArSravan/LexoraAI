"""Lexora AI - Streamlit front end.   Run:  streamlit run app.py   (the API must be running: python main.py)
On Streamlit Community Cloud the entry point is streamlit_app.py, which starts the API and then runs this file."""
import streamlit as st

st.set_page_config(page_title="Lexora AI", page_icon="⚖️", layout="wide", initial_sidebar_state="auto")

from frontend import api, theme, ui  # noqa: E402
from frontend.views import cases, chat, dashboard, evaluation, settings  # noqa: E402

st.markdown(theme.CSS, unsafe_allow_html=True)
with st.sidebar:
    st.markdown(theme.brand(), unsafe_allow_html=True)

nav = st.navigation([
    st.Page(cases.render, title="Cases and documents", icon="🗂️", url_path="", default=True),
    st.Page(chat.render, title="Ask", icon="💬", url_path="ask"),
    st.Page(dashboard.render, title="Dashboard", icon="📊", url_path="dashboard"),
    st.Page(evaluation.render, title="Evaluation", icon="🧪", url_path="evaluation"),
    st.Page(settings.render, title="Settings", icon="⚙️", url_path="settings"),
])

status = None
with st.sidebar:
    st.divider()
    try:
        status = api.get("/status")
    except api.ApiError:
        st.markdown("🔴 API offline")
        st.caption("Start it with `python main.py`")
        st.caption("Local-first: documents never leave this machine.")
    else:
        llm = status["ollama"]
        hosted = ui.is_hosted(llm)
        st.markdown("🟢 API online")
        if hosted:
            st.markdown(f"{'🟢' if llm['connected'] and llm['model_available'] else '🔴'} Hosted model · {llm['model']}")
            if not llm["connected"]:
                st.caption(llm.get("error") or "The model API is not reachable.")
        else:
            st.markdown(f"{'🟢' if llm['model_available'] else '🔴'} Ollama · {llm['model']}"
                        if llm["connected"] else "🔴 Ollama offline")
            if llm["connected"] and not llm["model_available"]:
                st.caption(f"Run: ollama pull {llm['model']}")
        st.markdown(f"{'🟢' if status['ocr_available'] else '🟠'} OCR (Tesseract)")
        st.caption("The question and the retrieved passages are sent to the model provider." if hosted
                   else "Local-first: documents never leave this machine.")

if status and status.get("cloud"):
    st.markdown(theme.banner(
        "Public demo. The answers are written by a hosted language model, so your question and the passages found for it are sent to "
        "its provider: do not upload confidential documents. The number of questions answered per hour is limited."),
        unsafe_allow_html=True)

nav.run()
