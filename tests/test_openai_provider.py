"""llm.openai_provider against a real local HTTP server (no model needed)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.config import Config
from llm import openai_provider
from llm.factory import create_client
from llm.openai_provider import OpenAICompatProvider


class FakeServer(ThreadingHTTPServer):
    """Answers chat requests from ``replies``: (status, content, delay)."""

    daemon_threads = True

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.replies: list[tuple[int, str | None, float]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, status: int, data: dict) -> None:
                raw = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                self._send(200, {"data": [{"id": "m"}]})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.server.requests.append({"path": self.path, **body})
                status, content, delay = self.server.replies.pop(0)
                time.sleep(delay)
                try:
                    if status == 200:
                        self._send(200, {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 3}})
                    else:
                        self._send(status, {"error": content})
                except OSError:
                    pass  # the client gave up waiting

        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/v1"


@pytest.fixture()
def server(monkeypatch):
    monkeypatch.setattr(openai_provider, "RETRY_WAIT", 0.05)
    srv = FakeServer()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_request_and_answer(server):
    server.replies = [(200, "hi", 0)]
    result = OpenAICompatProvider("m", server.url, reasoning_effort="low").generate("hello", max_tokens=9)
    assert (result.text, result.model, result.usage) == ("hi", "m", {"total_tokens": 3})
    assert server.requests == [{
        "path": "/v1/chat/completions", "model": "m", "max_tokens": 9, "temperature": 0,
        "reasoning_effort": "low", "messages": [{"role": "user", "content": "hello"}],
    }]


def test_missing_content_is_empty_text(server):
    server.replies = [(200, None, 0)]
    assert OpenAICompatProvider("m", server.url).generate("hello").text == ""


def test_server_error_is_retried_once(server):
    server.replies = [(500, "RAM low", 0), (200, "ok", 0)]
    assert OpenAICompatProvider("m", server.url).generate("hello").text == "ok"

    server.replies = [(500, "RAM low", 0), (500, "RAM low", 0), (200, "never", 0)]
    with pytest.raises(RuntimeError, match="RAM low"):
        OpenAICompatProvider("m", server.url).generate("hello")
    assert len(server.requests) == 4


def test_client_error_is_not_retried(server):
    server.replies = [(400, "bad", 0)]
    with pytest.raises(RuntimeError, match="400"):
        OpenAICompatProvider("m", server.url).generate("hello")
    assert len(server.requests) == 1


def test_timeout_covers_the_retry_too(server):
    server.replies = [(500, "RAM low", 0.7), (200, "late", 5)]
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="ReadTimeout|timed out"):
        OpenAICompatProvider("m", server.url, timeout=1.0).generate("hello")
    assert time.monotonic() - start < 1.5  # a fresh timeout per attempt would take 1.75


def test_server_not_running_fails_fast(server):
    server.shutdown()
    server.server_close()
    provider = OpenAICompatProvider("m", server.url)
    start = time.monotonic()
    with pytest.raises(RuntimeError):
        provider.generate("hello")
    with pytest.raises(RuntimeError, match="No answer"):
        provider.check()
    assert time.monotonic() - start < 4


def test_check_needs_the_configured_model(server):
    OpenAICompatProvider("m", server.url).check()
    with pytest.raises(RuntimeError, match="does not serve 'other'"):
        OpenAICompatProvider("other", server.url).check()
    assert server.requests == []  # no generation spent


def test_local_requests_skip_the_proxy(server, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    server.replies = [(200, "direct", 0)]
    assert OpenAICompatProvider("m", server.url).generate("hello").text == "direct"


def test_create_client_uses_the_config(monkeypatch):
    cfg = Config(openai_base_url="http://example.invalid/v1", llm_timeout=7)
    monkeypatch.setattr("core.config.load_config", lambda: cfg)
    provider = create_client("openai/m", reasoning_effort="low")
    assert provider.model_name == "m"
    assert str(provider._client.base_url) == "http://example.invalid/v1/"
    assert (provider._timeout, provider._reasoning_effort) == (7, "low")
