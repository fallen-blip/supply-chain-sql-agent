"""Minimal client for OpenAI-compatible chat completions endpoints.

Works with any server that implements POST {base_url}/chat/completions with
function calling: GitHub Models, OpenAI, Azure, Ollama (/v1), LM Studio,
vLLM and so on. Uses plain `requests`, no vendor SDK.

Handles rate limits (429 with Retry-After, else exponential backoff), server
errors, timeouts, and optional pacing between requests so a free tier with a
requests-per-minute cap is not hammered.
"""

from __future__ import annotations

import email.utils
import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import requests


class LLMError(RuntimeError):
    """The model endpoint failed in a way retries did not fix."""


class RateLimitExhausted(LLMError):
    """The endpoint asked us to wait longer than we are willing to (for example a daily quota)."""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ChatResult:
    message: dict[str, Any]  # the message object as the server returned it
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    finish_reason: str | None = None

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.message.get("tool_calls") or []

    @property
    def content(self) -> str:
        return self.message.get("content") or ""


class ChatModel(Protocol):
    name: str
    requests_made: int

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResult: ...


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time())


class OpenAICompatibleClient:
    """Chat completions over HTTP."""

    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout_s: float = 60.0,
        max_retries: int = 5,
        backoff_base_s: float = 2.0,
        max_wait_s: float = 120.0,
        min_interval_s: float = 0.0,
        temperature: float | None = 0.0,
        max_tokens: int | None = 1024,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.max_wait_s = max_wait_s
        self.min_interval_s = min_interval_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.session = session or requests.Session()
        self.sleep = sleep
        self.requests_made = 0
        self.retries = 0
        self._last_request_at: float | None = None
        self._rng = random.Random(0)

    @classmethod
    def from_env(cls, model: str | None = None, **kwargs: Any) -> OpenAICompatibleClient:
        base_url = os.environ.get("LLM_BASE_URL")
        model = model or os.environ.get("LLM_MODEL")
        if not base_url or not model:
            raise LLMError("Set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY if the endpoint needs one).")
        return cls(base_url=base_url, model=model, api_key=os.environ.get("LLM_API_KEY"), **kwargs)

    @property
    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _pace(self) -> None:
        if self.min_interval_s <= 0 or self._last_request_at is None:
            return
        wait = self.min_interval_s - (time.monotonic() - self._last_request_at)
        if wait > 0:
            self.sleep(wait)

    def _backoff(self, attempt: int) -> float:
        return self.backoff_base_s * (2**attempt) * (0.5 + self._rng.random())

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResult:
        body: dict[str, Any] = {"model": self.name, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens

        last_error = "unknown error"
        for attempt in range(self.max_retries + 1):
            self._pace()
            start = time.perf_counter()
            self._last_request_at = time.monotonic()
            self.requests_made += 1
            try:
                resp = self.session.post(self.url, headers=self._headers(), json=body, timeout=self.timeout_s)
            except (requests.Timeout, requests.ConnectionError) as err:
                last_error = f"{type(err).__name__}: {err}"
                if attempt < self.max_retries:
                    self.retries += 1
                    self.sleep(self._backoff(attempt))
                    continue
                raise LLMError(f"Request failed after {attempt + 1} attempts: {last_error}") from err
            latency = time.perf_counter() - start

            if resp.status_code in self.RETRY_STATUS:
                wait = _parse_retry_after(resp.headers.get("Retry-After"))
                if wait is None:
                    wait = self._backoff(attempt)
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if wait > self.max_wait_s:
                    raise RateLimitExhausted(f"Endpoint asked to wait {wait:.0f}s ({last_error})")
                if attempt < self.max_retries:
                    self.retries += 1
                    self.sleep(wait)
                    continue
                raise LLMError(f"Gave up after {attempt + 1} attempts: {last_error}")
            if resp.status_code >= 400:
                raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")

            try:
                data = resp.json()
                choice = data["choices"][0]
            except (ValueError, KeyError, IndexError) as err:
                ctype = resp.headers.get("Content-Type", "?")
                final_url = getattr(resp, "url", "?")
                raise LLMError(
                    f"Unexpected response (HTTP {resp.status_code}, {ctype}, final URL {final_url}): "
                    f"{resp.text[:300]}"
                ) from err
            usage = data.get("usage") or {}
            return ChatResult(
                message=choice.get("message") or {},
                usage=Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)),
                latency_s=latency,
                finish_reason=choice.get("finish_reason"),
            )
        raise LLMError(last_error)  # pragma: no cover - loop always returns or raises


# ---- offline fake ------------------------------------------------------------


def tool_call(name: str, arguments: dict[str, Any] | None = None, call_id: str | None = None) -> dict[str, Any]:
    """Build one tool call in the chat completions wire format."""
    return {
        "id": call_id or f"call_{name}_{random.Random(json.dumps(arguments, sort_keys=True)).randint(0, 10**8)}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments or {})},
    }


class ScriptedLLM:
    """Replays a fixed list of responses. Used in tests and in `scagent eval --dry-run`.

    Each script item is either a list of tool calls (built with `tool_call`) or a
    plain string, which becomes a text reply with no tool calls.
    """

    def __init__(self, script: list[list[dict[str, Any]] | str], name: str = "scripted"):
        self.script = list(script)
        self.name = name
        self.requests_made = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResult:
        self.seen_messages.append([dict(m) for m in messages])
        self.requests_made += 1
        if not self.script:
            return ChatResult(message={"content": "I have nothing more to say."}, usage=Usage(10, 5))
        item = self.script.pop(0)
        if isinstance(item, str):
            message: dict[str, Any] = {"content": item}
        else:
            message = {"content": None, "tool_calls": item}
        prompt_tokens = sum(len(json.dumps(m)) for m in messages) // 4
        return ChatResult(message=message, usage=Usage(prompt_tokens, 20), latency_s=0.0)
