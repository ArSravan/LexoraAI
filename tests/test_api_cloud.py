"""The API parts that matter for a public deployment: the key never leaves the server, the status says which model is used, and
questions are limited."""
import pytest
from fastapi.testclient import TestClient

from api import routes
from api.app import create_app
from config import get_settings
from tests.test_api_documents import case_id, client, upload_ok  # noqa: F401  (fixtures and helpers)


def test_the_api_key_is_never_sent_to_the_browser(fake_embedder, monkeypatch):
    c = TestClient(create_app())
    rows = {r["name"]: r for r in c.get("/api/settings").json()}
    assert rows["llm_api_key"]["value"] == "(not set)"
    monkeypatch.setenv("LEXORA_LLM_API_KEY", "sk-very-secret-value")
    get_settings.cache_clear()
    r = c.get("/api/settings")
    assert "sk-very-secret-value" not in r.text and {x["name"]: x for x in r.json()}["llm_api_key"]["value"] == "(set)"
    assert "sk-very-secret-value" not in c.get("/api/status").text


def test_status_names_the_provider_the_cloud_flag_and_the_memory(fake_embedder, monkeypatch):
    c = TestClient(create_app())
    st = c.get("/api/status").json()
    assert st["ollama"]["provider"] == "ollama" and st["cloud"] is False and st["demo_limit"] == 60
    assert st["memory_mb"] is None or st["memory_mb"] > 10
    monkeypatch.setenv("LEXORA_CLOUD_DEMO", "true")
    monkeypatch.setenv("LEXORA_LLM_PROVIDER", "openai")
    monkeypatch.setenv("LEXORA_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("LEXORA_LLM_API_KEY", "k")
    monkeypatch.setenv("LEXORA_LLM_MODEL", "m")
    get_settings.cache_clear()
    st = c.get("/api/status").json()
    assert st["cloud"] is True and st["ollama"]["provider"] == "openai" and st["ollama"]["connected"] is False
    assert st["settings"]["model"] == "m" and "Cannot reach" in st["ollama"]["error"]


def test_an_unknown_provider_does_not_break_the_status_page_and_makes_asking_fail_clearly(client, case_id, eu_style_pdf, monkeypatch):
    upload_ok(client, case_id, eu_style_pdf, "Statute.pdf")
    monkeypatch.setenv("LEXORA_LLM_PROVIDER", "carrier-pigeon")
    get_settings.cache_clear()
    st = client.get("/api/status").json()
    assert st["ollama"]["connected"] is False and "must be 'ollama' or 'openai'" in st["ollama"]["error"]
    r = client.post(f"/api/cases/{case_id}/ask", json={"question": "What are the fines under the Regulation?"})
    assert r.status_code == 503 and "carrier-pigeon" in r.json()["detail"]


@pytest.fixture
def fresh_limiter(monkeypatch):
    routes._ask_times.clear()
    yield
    routes._ask_times.clear()


def test_the_demo_limits_questions_per_hour_for_the_whole_application(client, case_id, eu_style_pdf, fake_reranker, monkeypatch, fresh_limiter):
    upload_ok(client, case_id, eu_style_pdf, "Statute.pdf")
    monkeypatch.setenv("LEXORA_CLOUD_DEMO", "true")
    monkeypatch.setenv("LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR", "2")
    monkeypatch.setenv("LEXORA_OLLAMA_BASE_URL", "http://127.0.0.1:9")
    get_settings.cache_clear()
    url = f"/api/cases/{case_id}/ask"
    body = {"question": "What are the fines under the Regulation?"}
    assert client.post(url, json=body).status_code == 200 and client.post(url, json=body).status_code == 200
    r = client.post(url, json=body)
    assert r.status_code == 429 and "at most 2 questions per hour" in r.json()["detail"]
    assert client.post(url + "/stream", json=body).status_code == 429                          # the streaming route is limited too


def test_the_limit_expires_after_an_hour_and_is_off_for_a_normal_run(monkeypatch, fresh_limiter):
    monkeypatch.setenv("LEXORA_DEMO_MAX_QUESTIONS_PER_HOUR", "1")
    get_settings.cache_clear()
    for _ in range(5):
        routes._rate_limit()                                                                      # not a demo: never limited
    monkeypatch.setenv("LEXORA_CLOUD_DEMO", "true")
    get_settings.cache_clear()
    now = [1000.0]
    monkeypatch.setattr(routes.time, "time", lambda: now[0])
    routes._rate_limit()
    with pytest.raises(Exception) as e:
        routes._rate_limit()
    assert getattr(e.value, "status_code", None) == 429
    now[0] += 3601
    routes._rate_limit()                                                                          # an hour later it is allowed again
