"""The one-process deployment: secrets, defaults, the API on a thread, the embedding seed and the demo case."""
import os
import socket
import sqlite3
import sys
import types
from pathlib import Path

import pytest

from config import get_settings
from scripts import build_demo_seed
from services import cloud, indexer, jobs
from tests.conftest import make_pdf


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def api(fake_embedder, fake_reranker):
    port = free_port()
    assert cloud.start_api(port=port, wait=20)
    yield f"http://127.0.0.1:{port}"
    cloud.stop_api()


# ------------------------------------------------------------------------------ secrets and defaults
def test_only_lexora_secrets_reach_the_environment_and_an_existing_variable_wins():
    env = {"LEXORA_LLM_MODEL": "mine"}
    applied = cloud.apply_secrets({"LEXORA_LLM_API_KEY": "sk-1", "lexora_llm_base_url": "https://x/v1", "LEXORA_LLM_MODEL": "theirs",
                                   "OTHER": "no", "LEXORA_NESTED": {"a": 1}, "LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR": 25, "LEXORA_FLAG": True}, env)
    assert env == {"LEXORA_LLM_MODEL": "mine", "LEXORA_LLM_API_KEY": "sk-1", "LEXORA_LLM_BASE_URL": "https://x/v1",
                   "LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR": "25", "LEXORA_FLAG": "True"}
    assert sorted(applied) == ["LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR", "LEXORA_FLAG", "LEXORA_LLM_API_KEY", "LEXORA_LLM_BASE_URL"]
    assert "sk-1" not in " ".join(applied)                                       # names only, never values


def test_defaults_suit_a_small_public_machine_and_respect_what_the_host_set():
    env = {}
    cloud.cloud_defaults(env, port=8123)
    assert env["LEXORA_CLOUD_DEMO"] == "true" and env["LEXORA_MAX_UPLOAD_MB"] == "10" and env["LEXORA_API_URL"] == "http://127.0.0.1:8123"
    assert env["LEXORA_STORAGE_DIR"].endswith("lexora-storage") and "LEXORA_LLM_PROVIDER" not in env
    env2 = {"LEXORA_MAX_UPLOAD_MB": "3", "LEXORA_LLM_API_KEY": "k"}
    cloud.cloud_defaults(env2)
    assert env2["LEXORA_MAX_UPLOAD_MB"] == "3" and env2["LEXORA_LLM_PROVIDER"] == "openai"     # a key means a hosted model
    env3 = {"LEXORA_LLM_API_KEY": "k", "LEXORA_LLM_PROVIDER": "ollama"}
    cloud.cloud_defaults(env3)
    assert env3["LEXORA_LLM_PROVIDER"] == "ollama"


def test_the_sqlite_shim_swaps_only_an_old_sqlite_and_only_when_the_replacement_exists(monkeypatch):
    import sqlite3 as real
    fake = types.ModuleType("pysqlite3")
    monkeypatch.setitem(sys.modules, "pysqlite3", fake)
    monkeypatch.setitem(sys.modules, "sqlite3", real)
    monkeypatch.setattr(real, "sqlite_version_info", (3, 40, 0))
    assert cloud.sqlite_shim() is False and sys.modules["sqlite3"] is real       # new enough: untouched
    monkeypatch.setattr(real, "sqlite_version_info", (3, 34, 1))
    assert cloud.sqlite_shim() is True and sys.modules["sqlite3"] is fake         # too old and pysqlite3 is there
    monkeypatch.setitem(sys.modules, "sqlite3", real)
    monkeypatch.setitem(sys.modules, "pysqlite3", None)                           # not installed
    assert cloud.sqlite_shim() is False and sys.modules["sqlite3"] is real


# ------------------------------------------------------------------------------ the embedding seed
def test_the_seed_is_copied_once_and_never_overwrites_a_cache(tmp_path):
    seed, storage = tmp_path / "seed.sqlite", tmp_path / "storage"
    assert cloud.seed_embedding_cache(seed, storage) is False                      # no seed file
    seed.write_bytes(b"seed")
    assert cloud.seed_embedding_cache(seed, storage) is True
    assert (storage / "cache" / "embeddings.sqlite").read_bytes() == b"seed"
    (storage / "cache" / "embeddings.sqlite").write_bytes(b"mine")
    assert cloud.seed_embedding_cache(seed, storage) is False
    assert (storage / "cache" / "embeddings.sqlite").read_bytes() == b"mine"


def test_a_seeded_cache_means_indexing_never_runs_the_embedding_model(fake_embedder, eu_style_pdf, tmp_path, monkeypatch):
    out = tmp_path / "seed" / "embeddings.sqlite"
    r = build_demo_seed.build([eu_style_pdf], out)
    assert r["entries"] > 5 and out.is_file() and r["megabytes"] >= 0 and r["documents"] == ["Statute.pdf"]
    n_encoded = len(fake_embedder.encoded)
    assert n_encoded >= r["entries"]                                              # the build did run the model
    # a fresh storage folder that starts from the seed
    monkeypatch.setenv("LEXORA_STORAGE_DIR", str(tmp_path / "fresh"))
    get_settings.cache_clear()
    assert cloud.seed_embedding_cache(out) is True
    indexer.index_pdf("c1", "d1", eu_style_pdf, "Statute.pdf")
    assert len(fake_embedder.encoded) == n_encoded                                # nothing was embedded again
    assert len(indexer.case_chunks("c1")) > 5                                      # and the document is searchable


def test_the_seed_builder_leaves_the_environment_as_it_found_it(fake_embedder, simple_pdf, tmp_path, monkeypatch):
    monkeypatch.setenv("LEXORA_STORAGE_DIR", str(tmp_path / "mine"))
    build_demo_seed.build([simple_pdf], tmp_path / "s.sqlite")
    assert os.environ["LEXORA_STORAGE_DIR"] == str(tmp_path / "mine")
    with sqlite3.connect(tmp_path / "s.sqlite") as c:
        assert c.execute("SELECT COUNT(*) FROM emb").fetchone()[0] >= 1


def test_the_seed_builder_command(fake_embedder, simple_pdf, tmp_path, capsys):
    assert build_demo_seed.main([str(simple_pdf), "--out", str(tmp_path / "o.sqlite")]) == 0
    assert "embeddings" in capsys.readouterr().out and (tmp_path / "o.sqlite").is_file()


# ------------------------------------------------------------------------------ the API on a thread and the demo case
def test_start_api_serves_on_a_background_thread_and_is_idempotent(api):
    import requests
    assert requests.get(api + "/api/health", timeout=5).json() == {"status": "ok"}
    port = int(api.rsplit(":", 1)[1])
    assert cloud.start_api(port=port, wait=5) is True                              # a second call changes nothing


def test_start_api_reuses_an_api_that_is_already_running(fake_embedder, fake_reranker):
    import threading
    import uvicorn
    from api.app import create_app
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        pass
    try:
        assert cloud.start_api(port=port, wait=10) is True and cloud._server is None   # it did not start a second one
    finally:
        server.should_exit = True


def test_the_demo_case_is_created_filled_and_never_duplicated(api, tmp_path):
    import requests
    samples = tmp_path / "samples"
    samples.mkdir()
    make_pdf(samples / "One.pdf", [[(60, 700, "Article 1 The first document says something about fines.")]])
    make_pdf(samples / "Two.pdf", [[(60, 700, "Article 1 The second document says something about notices.")]])
    first = cloud.ensure_demo_case(api, samples)
    assert sorted(first["uploaded"]) == ["One.pdf", "Two.pdf"] and len(first["jobs"]) == 2
    assert all(jobs.wait(j, 60)["status"] == "done" for j in first["jobs"])
    again = cloud.ensure_demo_case(api, samples)
    assert again["case_id"] == first["case_id"] and again["uploaded"] == [] and again["jobs"] == []
    make_pdf(samples / "Three.pdf", [[(60, 700, "Article 1 A third document about definitions and scope.")]])
    third = cloud.ensure_demo_case(api, samples)
    assert third["uploaded"] == ["Three.pdf"]
    cases = requests.get(api + "/api/cases", timeout=5).json()
    assert [c["title"] for c in cases].count(cloud.DEMO_TITLE) == 1
    docs = requests.get(f"{api}/api/cases/{first['case_id']}/documents", timeout=5).json()
    assert sorted(d["filename"] for d in docs) == ["One.pdf", "Three.pdf", "Two.pdf"]


# ------------------------------------------------------------------------------ the entry file
def test_the_entry_file_boots_once_then_runs_the_normal_application(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    calls = []
    for name in [k for k in os.environ if k.startswith("LEXORA_")] + ["LEXORA_CLOUD_DEMO", "LEXORA_STORAGE_DIR", "LEXORA_MAX_UPLOAD_MB",
                                                                      "LEXORA_LLM_PROVIDER"]:
        monkeypatch.setenv(name, os.environ.get(name, ""))                           # registers the original value for restoring
        if name not in os.environ or not os.environ[name]:
            monkeypatch.delenv(name)                                                 # the entry file sets its own defaults
    get_settings.cache_clear()
    monkeypatch.setattr(cloud, "sqlite_shim", lambda: calls.append("shim") or False)
    monkeypatch.setattr(cloud, "start_api", lambda *a, **k: calls.append("api") or False)
    monkeypatch.setattr(cloud, "seed_embedding_cache", lambda *a, **k: calls.append("seed") or False)
    monkeypatch.setattr(cloud, "ensure_demo_case", lambda *a, **k: calls.append("demo") or {})
    monkeypatch.setenv("LEXORA_API_URL", "http://127.0.0.1:9")                       # nothing listens: the app must say so
    st.cache_resource.clear()
    entry = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    at = AppTest.from_file(entry, default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls[0] == "shim" and calls.count("api") == 1 and "seed" in calls
    assert any("API offline" in m.value for m in at.sidebar.markdown)                # the normal app ran (and reports the dead API)
    at.run()
    assert calls.count("api") == 1                                                    # a rerun does not boot again
    st.cache_resource.clear()
    monkeypatch.undo()                                                                # the defaults the entry file set must not outlive it
    get_settings.cache_clear()
    assert get_settings().max_upload_mb == 50 and get_settings().cloud_demo is False
