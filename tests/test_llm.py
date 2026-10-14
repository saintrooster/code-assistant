"""Answer model client: retry before the first token, never reveal the key."""

import json

import httpx
import pytest
from pydantic import SecretStr

from app.providers import (
    LLM,
    LLMError,
)
from app.settings import Settings

KEY = "sk-secret-value"


def settings() -> Settings:
    return Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=None,
        llm_api_key=SecretStr(KEY),
        transient_max_retries=3,
    )


def sse(text: str) -> str:
    return (
        'data: {"choices":[{"delta":{"content":"' + text + '"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1},"model":"gpt-4o-mini"}\n\n'
        "data: [DONE]\n\n"
    )


def test_retries_429_before_a_token() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": "slow"})
        return httpx.Response(200, text=sse("Hi"))

    slept: list[float] = []
    client = LLM(settings(), transport=httpx.MockTransport(handler), sleep=slept.append)
    tokens = list(client.stream("question", 1500))
    assert tokens == ["Hi"]
    assert len(calls) == 2
    assert slept == [0.5]
    assert b"tools" not in calls[0].content
    sent = json.loads(calls[0].content)
    assert sent["model"] == "gpt-6-luna"
    assert sent["reasoning_effort"] == "none"
    assert sent["max_completion_tokens"] == 1500
    assert calls[0].headers["authorization"] == f"Bearer {KEY}"


def test_does_not_retry_400() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(400, json={"error": KEY})

    client = LLM(
        settings(), transport=httpx.MockTransport(handler), sleep=lambda _seconds: None
    )
    with pytest.raises(LLMError) as caught:
        list(client.stream("question", 1500))
    assert len(calls) == 1
    assert caught.value.retryable is False
    assert KEY not in str(caught.value)
