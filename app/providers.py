"""The two models: numbers for search, and the text of an answer."""

import json
import time
from collections.abc import Callable, Generator
from typing import Any

import httpx
from pydantic import BaseModel, SecretStr

from app.settings import Settings, count_tokens

RETRY_STATUSES = {429, 500, 502, 503, 504}


class EmbeddingError(Exception):
    """The embedding provider refused or never answered.

    retryable is True for 429, 5xx, and timeouts, and False for a 400.
    """

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.retryable = retryable


class EmbeddingBatch(BaseModel):
    vectors: list[list[float]]
    model: str
    token_count: int


class Embedder:
    """Calls an OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._sleep = sleep

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        key = self._settings.embedding_api_key
        if key is None or not key.get_secret_value():
            raise EmbeddingError(
                "missing_api_key",
                "embedding API key is not configured",
                retryable=False,
            )
        delay = 0.5
        last: EmbeddingError | None = None
        for attempt in range(self._settings.transient_max_retries):
            try:
                return self._once(texts, key)
            except EmbeddingError as error:
                if (
                    not error.retryable
                    or attempt + 1 == self._settings.transient_max_retries
                ):
                    raise
                last = error
                self._sleep(delay)
                delay *= 2
        raise last or EmbeddingError("unavailable", "embedding failed", retryable=True)

    def _once(self, texts: list[str], key: SecretStr) -> EmbeddingBatch:
        url = self._settings.embedding_base_url.rstrip("/") + "/embeddings"
        timeout = self._settings.embedding_timeout_seconds
        try:
            with httpx.Client(transport=self._transport, timeout=timeout) as client:
                response = client.post(
                    url,
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json={"model": self._settings.embedding_model, "input": texts},
                )
        except httpx.TimeoutException as error:
            raise EmbeddingError(
                "timeout", "embedding request timed out", retryable=True
            ) from error
        except httpx.TransportError as error:
            raise EmbeddingError(
                "unavailable", "embedding provider is unreachable", retryable=True
            ) from error
        if response.status_code in RETRY_STATUSES:
            raise EmbeddingError(
                "unavailable",
                f"embedding provider returned status {response.status_code}",
                retryable=True,
            )
        if response.status_code >= 400:
            raise EmbeddingError(
                "rejected",
                f"embedding provider returned status {response.status_code}",
                retryable=False,
            )
        return _batch(response.json(), len(texts))


class FakeEmbedder:
    """Deterministic vectors for tests. No network and no API key."""

    def __init__(
        self,
        *,
        fail_times: int = 0,
        permanent: bool = False,
        fail_after: int | None = None,
    ) -> None:
        self.fail_times = fail_times
        self.permanent = permanent
        self.fail_after = fail_after
        self.calls = 0
        self.model = "fake-embedder"

    def embed(self, texts: list[str]) -> EmbeddingBatch:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise EmbeddingError("rejected", "stopped after a batch", retryable=False)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise EmbeddingError(
                "unavailable",
                "temporary embedding failure",
                retryable=not self.permanent,
            )
        vectors = [[0.1, 0.2, 0.3, float(index)] for index in range(len(texts))]
        return EmbeddingBatch(
            vectors=vectors,
            model=self.model,
            token_count=sum(count_tokens(text) for text in texts),
        )


def _batch(payload: dict[str, Any], expected: int) -> EmbeddingBatch:
    rows = sorted(payload.get("data") or [], key=lambda row: row.get("index", 0))
    vectors = [list(row["embedding"]) for row in rows]
    if len(vectors) != expected or any(not vector for vector in vectors):
        raise EmbeddingError(
            "rejected",
            "embedding provider returned the wrong number of vectors",
            retryable=False,
        )
    usage = payload.get("usage") or {}
    token_count = int(usage.get("total_tokens") or 0)
    model = str(payload.get("model") or "")
    return EmbeddingBatch(vectors=vectors, model=model, token_count=token_count)


RETRY_STATUSES = {429, 500, 502, 503, 504}


class LLMError(Exception):
    """The answer model refused or never answered."""

    def __init__(self, code: str, message: str, *, retryable: bool) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.retryable = retryable


class Usage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int


class LLM:
    """Streams an OpenAI-compatible chat completion."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._sleep = sleep

    def stream(
        self, prompt: str, max_output_tokens: int
    ) -> Generator[str, None, Usage]:
        key = self._settings.llm_api_key
        if key is None or not key.get_secret_value():
            raise LLMError(
                "missing_api_key",
                "answer model API key is not configured",
                retryable=False,
            )
        delay = 0.5
        last: LLMError | None = None
        started = False
        for attempt in range(self._settings.transient_max_retries):
            try:
                pending = self._once(prompt, max_output_tokens, key)
                while True:
                    try:
                        piece = next(pending)
                    except StopIteration as stopped:
                        usage = stopped.value
                        if not isinstance(usage, Usage):
                            usage = Usage(
                                model=self._settings.llm_model,
                                input_tokens=0,
                                output_tokens=0,
                            )
                        return usage
                    started = True
                    yield piece
            except LLMError as error:
                if (
                    started
                    or not error.retryable
                    or attempt + 1 == self._settings.transient_max_retries
                ):
                    raise
                last = error
                self._sleep(delay)
                delay *= 2
        raise last or LLMError("unavailable", "answer model failed", retryable=True)

    def _once(
        self, prompt: str, max_output_tokens: int, key: SecretStr
    ) -> Generator[str, None, Usage]:
        url = self._settings.llm_base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self._settings.llm_model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": max_output_tokens,
            "temperature": 0,
            # Luna can spend the output budget on hidden reasoning. This chat
            # needs the words of the answer, so reasoning stays off.
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        usage = Usage(model=self._settings.llm_model, input_tokens=0, output_tokens=0)
        try:
            with (
                httpx.Client(
                    transport=self._transport,
                    timeout=self._settings.llm_timeout_seconds,
                ) as client,
                client.stream(
                    "POST",
                    url,
                    headers={"Authorization": f"Bearer {key.get_secret_value()}"},
                    json=body,
                ) as response,
            ):
                if response.status_code in RETRY_STATUSES:
                    response.read()
                    raise LLMError(
                        "unavailable",
                        f"answer model returned status {response.status_code}",
                        retryable=True,
                    )
                if response.status_code >= 400:
                    response.read()
                    raise LLMError(
                        "rejected",
                        f"answer model returned status {response.status_code}",
                        retryable=False,
                    )
                finished = False
                for line in response.iter_lines():
                    piece, chunk_usage, terminal = _event(line)
                    finished |= terminal
                    if piece:
                        yield piece
                    if chunk_usage is not None:
                        usage = chunk_usage
                if not finished:
                    raise LLMError(
                        "stream_interrupted",
                        "Answer stream ended prematurely.",
                        retryable=True,
                    )
        except httpx.TimeoutException as error:
            raise LLMError(
                "timeout", "answer model timed out", retryable=True
            ) from error
        except httpx.TransportError as error:
            raise LLMError(
                "unavailable", "answer model is unreachable", retryable=True
            ) from error
        return usage


class FakeLLM:
    """Scripted tokens for tests. No network and no API key."""

    def __init__(
        self,
        answer: str = "",
        *,
        error: LLMError | None = None,
        model: str = "fake-llm",
    ) -> None:
        self.answer = answer
        self.error = error
        self.model = model
        self.calls = 0
        self.prompts: list[str] = []
        self.max_output_tokens: int | None = None

    def stream(
        self, prompt: str, max_output_tokens: int
    ) -> Generator[str, None, Usage]:
        self.calls += 1
        self.prompts.append(prompt)
        self.max_output_tokens = max_output_tokens
        if self.error is not None:
            raise self.error
        step = 12
        for start in range(0, len(self.answer), step):
            yield self.answer[start : start + step]
        return Usage(
            model=self.model,
            input_tokens=count_tokens(prompt),
            output_tokens=count_tokens(self.answer),
        )


def _event(line: str) -> tuple[str, Usage | None, bool]:
    if not line or line.startswith(":"):
        return "", None, False
    if line.startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]":
        return "", None, True
    if not line:
        return "", None, False
    try:
        payload: dict[str, Any] = json.loads(line)
    except json.JSONDecodeError as error:
        raise LLMError(
            "rejected", "answer model returned invalid data", retryable=False
        ) from error
    usage = None
    raw_usage = payload.get("usage")
    if isinstance(raw_usage, dict):
        usage = Usage(
            model=str(payload.get("model") or ""),
            input_tokens=int(raw_usage.get("prompt_tokens") or 0),
            output_tokens=int(raw_usage.get("completion_tokens") or 0),
        )
    choices = payload.get("choices") or []
    if not choices:
        return "", usage, False
    delta = choices[0].get("delta") or {}
    return (
        str(delta.get("content") or ""),
        usage,
        choices[0].get("finish_reason") is not None,
    )
