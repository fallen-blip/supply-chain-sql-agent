from __future__ import annotations

import pytest
import requests

from scagent.llm import LLMError, OpenAICompatibleClient, RateLimitExhausted


class FakeResponse:
    def __init__(self, status: int, body: dict | None = None, headers: dict | None = None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}
        self.text = str(body)

    def json(self):
        return self._body


OK_BODY = {
    "choices": [{"message": {"role": "x", "content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
}


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_client(responses, **kwargs):
    sleeps = []
    session = FakeSession(responses)
    client = OpenAICompatibleClient(
        "https://example.test/v1/", "test-model", "secret", session=session, sleep=sleeps.append, **kwargs
    )
    return client, session, sleeps


def test_success_parses_message_usage_and_request():
    client, session, _ = make_client([FakeResponse(200, OK_BODY)])
    out = client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert out.content == "hello" and out.usage.total_tokens == 14
    call = session.calls[0]
    assert call["url"] == "https://example.test/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer secret"
    assert call["json"]["model"] == "test-model" and call["json"]["tool_choice"] == "auto"


def test_429_uses_retry_after_then_succeeds():
    client, session, sleeps = make_client([
        FakeResponse(429, {"error": "rate"}, {"Retry-After": "7"}),
        FakeResponse(200, OK_BODY),
    ])
    out = client.chat([{"role": "user", "content": "hi"}])
    assert out.content == "hello"
    assert sleeps == [7.0] and len(session.calls) == 2 and client.retries == 1


def test_429_without_header_backs_off_exponentially():
    client, _, sleeps = make_client(
        [FakeResponse(429), FakeResponse(503), FakeResponse(200, OK_BODY)], backoff_base_s=1.0
    )
    client.chat([{"role": "user", "content": "hi"}])
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 1.5 and 1.0 <= sleeps[1] <= 3.0


def test_long_retry_after_stops_the_run():
    client, _, _ = make_client([FakeResponse(429, {}, {"Retry-After": "86400"})], max_wait_s=120)
    with pytest.raises(RateLimitExhausted):
        client.chat([{"role": "user", "content": "hi"}])


def test_gives_up_after_max_retries():
    client, session, _ = make_client([FakeResponse(500)] * 3, max_retries=2)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(session.calls) == 3


def test_timeout_is_retried():
    client, _, sleeps = make_client([requests.Timeout("slow"), FakeResponse(200, OK_BODY)])
    assert client.chat([{"role": "user", "content": "hi"}]).content == "hello"
    assert len(sleeps) == 1


def test_client_error_is_not_retried():
    client, session, _ = make_client([FakeResponse(400, {"error": "bad request"})])
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(session.calls) == 1


def test_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "local-model")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = OpenAICompatibleClient.from_env()
    assert client.url == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in client._headers()
