"""The hosted-model client, against a stub that speaks the OpenAI chat protocol, and its use by the answer pipeline."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from config import get_settings
from generation import llm_client
from generation.answer_generator import AnswerService
from generation.llm_client import OpenAICompatClient, make_client
from generation.ollama_client import OllamaClient, OllamaError
from tests.conftest import grounded_answer
from tests.test_evaluate import case, env, questions  # noqa: F401  (fixtures and helpers)


class Stub:
    """A tiny OpenAI-compatible server. ``cfg`` is changed by each test."""

    def __init__(self):
        self.cfg = {"key": "sk-test", "models": ["good-model"], "reply": "Hello world", "usage": True, "refuse": [], "rate_limit_first": False,
                    "think": False, "answer_from_prompt": False}
        self.requests: list[dict] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _auth(self):
                if self.headers.get("Authorization") != f"Bearer {stub.cfg['key']}":
                    self.send_response(401)
                    self.end_headers()
                    return False
                return True

            def do_GET(self):
                if not self._auth():
                    return
                if self.path.endswith("/models"):
                    body = json.dumps({"data": [{"id": m} for m in stub.cfg["models"]]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(payload)
                if not self._auth():
                    return
                if payload["model"] not in stub.cfg["models"]:
                    self.send_response(404)
                    self.end_headers()
                    return
                for name in stub.cfg["refuse"]:
                    if name in payload:
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(f"unknown parameter: {name}".encode())
                        return
                if stub.cfg["rate_limit_first"] and len(stub.requests) == 1:
                    self.send_response(429)
                    self.send_header("Retry-After", "0")
                    self.end_headers()
                    return
                reply = grounded_answer(payload["messages"]) if stub.cfg["answer_from_prompt"] else stub.cfg["reply"]
                if stub.cfg["think"]:
                    reply = "<think>let me reason</think>" + reply
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(0, len(reply), 7):
                    self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": reply[i:i + 7]}}]}) + "\n\n").encode())
                if stub.cfg["usage"]:
                    self.wfile.write(("data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def client(self, **kw):
        return OpenAICompatClient(self.url, kw.pop("key", "sk-test"), kw.pop("model", "good-model"), timeout=10, **kw)


@pytest.fixture
def stub():
    s = Stub()
    yield s
    s.server.shutdown()


MSG = [{"role": "user", "content": "hi"}]


def test_chat_streams_tokens_and_reports_usage(stub):
    seen = []
    r = stub.client().chat(MSG, on_token=seen.append)
    assert r.content == "Hello world" and "".join(seen) == "Hello world" and len(seen) > 1
    assert (r.prompt_tokens, r.completion_tokens) == (11, 7) and r.model == "good-model"
    p = stub.requests[0]
    assert p["stream"] is True and p["model"] == "good-model" and p["temperature"] == 0.1 and p["seed"] == 42
    assert p["stream_options"] == {"include_usage": True} and "response_format" not in p


def test_a_schema_request_becomes_json_mode_and_ollama_options_are_mapped(stub):
    stub.client().chat(MSG, fmt={"type": "object"}, options={"num_predict": 77, "temperature": 0.5})
    p = stub.requests[0]
    assert p["response_format"] == {"type": "json_object"} and p["max_tokens"] == 77 and p["temperature"] == 0.5


def test_thinking_blocks_are_removed_and_missing_usage_is_estimated(stub):
    stub.cfg.update(think=True, usage=False)
    r = stub.client().chat(MSG)
    assert r.content == "Hello world" and r.prompt_tokens > 0 and r.completion_tokens > 0


def test_a_parameter_the_provider_refuses_is_dropped_remembered_and_the_call_succeeds(stub):
    stub.cfg["refuse"] = ["stream_options"]
    c = stub.client()
    assert c.chat(MSG).content == "Hello world"
    assert "stream_options" in c._refused and "stream_options" in stub.requests[0] and "stream_options" not in stub.requests[1]
    n = len(stub.requests)
    c.chat(MSG)
    assert len(stub.requests) == n + 1 and "stream_options" not in stub.requests[-1]      # remembered: no second failed attempt


def test_errors_say_what_is_wrong_and_never_contain_the_key(stub):
    with pytest.raises(OllamaError, match="rejected the API key") as e:
        stub.client(key="sk-wrong").chat(MSG)
    assert "sk-wrong" not in str(e.value)
    with pytest.raises(OllamaError, match="does not know the model 'nope'"):
        stub.client(model="nope").chat(MSG)
    with pytest.raises(OllamaError, match="not reachable"):
        OpenAICompatClient("http://127.0.0.1:9/v1", "k", "m", timeout=2).chat(MSG)
    with pytest.raises(OllamaError, match="not configured"):
        OpenAICompatClient("", "", "").chat(MSG)


def test_a_rate_limit_is_retried_once(stub, monkeypatch):
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    stub.cfg["rate_limit_first"] = True
    assert stub.client().chat(MSG).content == "Hello world" and len(stub.requests) == 2


def test_status_reports_connection_model_and_errors(stub):
    ok = stub.client().status()
    assert ok["provider"] == "openai" and ok["connected"] and ok["model_available"] and ok["models"] == ["good-model"] and ok["error"] == ""
    assert stub.client(model="other").status()["model_available"] is False
    assert "rejected the API key" in stub.client(key="bad").status()["error"] and not stub.client(key="bad").status()["connected"]
    stub.cfg["models"] = []
    assert stub.client().status()["model_available"] is True                              # an empty list means unknown, not missing
    down = OpenAICompatClient("http://127.0.0.1:9/v1", "k", "m").status()
    assert down["connected"] is False and "Cannot reach" in down["error"]
    cfg = OpenAICompatClient("", "", "m").status()
    assert cfg["connected"] is False and "LEXORA_LLM_BASE_URL" in cfg["error"] and "LEXORA_LLM_API_KEY" in cfg["error"]


def test_the_factory_follows_the_setting(monkeypatch, stub):
    assert isinstance(make_client(), OllamaClient)
    for k, v in {"LLM_PROVIDER": "OpenAI", "LLM_BASE_URL": stub.url, "LLM_API_KEY": "sk-test", "LLM_MODEL": "good-model"}.items():
        monkeypatch.setenv(f"LEXORA_{k}", v)
    get_settings.cache_clear()
    c = make_client()
    assert isinstance(c, OpenAICompatClient) and c.model == "good-model" and c.chat(MSG).content == "Hello world"
    monkeypatch.setenv("LEXORA_LLM_PROVIDER", "carrier-pigeon")
    get_settings.cache_clear()
    with pytest.raises(OllamaError, match="must be 'ollama' or 'openai'"):
        make_client()


def test_the_answer_pipeline_works_with_a_hosted_model(env, stub):
    stub.cfg["answer_from_prompt"] = True
    service = AnswerService(stub.client())
    res = service.answer(case(env), questions()[0].question)
    assert not res.abstained and res.claims and res.claims[0].status == "VERIFIED" and res.model == "good-model"
    assert res.tokens["prompt"] == 11 and res.tokens["completion"] == 7
    assert any("EVIDENCE PASSAGES" in m["content"] for m in stub.requests[0]["messages"])
