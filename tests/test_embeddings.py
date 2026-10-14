"""Embedding client: retry 429 and 5xx, do not retry 400, never reveal the key."""

import logging

import httpx
import pytest
from pydantic import SecretStr

from app.providers import (
    Embedder,
    EmbeddingError,
)
from app.settings import Settings

KEY = "sk-secret-value"


def settings() -> Settings:
    return Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=SecretStr(KEY),
        transient_max_retries=3,
    )


def payload() -> dict:
    return {
        "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"total_tokens": 4},
    }


def scripted(responses: list[httpx.Response]):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses.pop(0)

    return calls, handler


def test_retries_429() -> None:
    calls, handler = scripted(
        [
            httpx.Response(429, json={"error": "slow"}),
            httpx.Response(200, json=payload()),
        ]
    )
    slept: list[float] = []
    embedder = Embedder(
        settings(), transport=httpx.MockTransport(handler), sleep=slept.append
    )
    batch = embedder.embed(["hello"])
    assert len(calls) == 2
    assert slept == [0.5]
    assert batch.model == "text-embedding-3-small"
    assert batch.token_count == 4
    assert batch.vectors == [[0.1, 0.2, 0.3]]
    assert calls[0].headers["authorization"] == f"Bearer {KEY}"


def test_retries_5xx() -> None:
    calls, handler = scripted(
        [
            httpx.Response(503, json={"error": "down"}),
            httpx.Response(200, json=payload()),
        ]
    )
    embedder = Embedder(
        settings(), transport=httpx.MockTransport(handler), sleep=lambda _seconds: None
    )
    batch = embedder.embed(["hello"])
    assert len(calls) == 2
    assert batch.vectors == [[0.1, 0.2, 0.3]]


def test_does_not_retry_400(caplog: pytest.LogCaptureFixture) -> None:
    calls, handler = scripted([httpx.Response(400, json={"error": "bad input"})])
    embedder = Embedder(
        settings(), transport=httpx.MockTransport(handler), sleep=lambda _seconds: None
    )
    with caplog.at_level(logging.DEBUG), pytest.raises(EmbeddingError) as caught:
        embedder.embed(["hello"])
    assert len(calls) == 1
    assert caught.value.retryable is False
    assert KEY not in str(caught.value)
    assert KEY not in caplog.text
