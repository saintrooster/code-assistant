"""Answer model. The API key comes from settings and is never logged.

The request has no tools and no other network access. Retries happen only
before the first token.
"""

import json
import time
from collections.abc import Callable, Generator
from typing import Any

import httpx
from pydantic import BaseModel, SecretStr

from app.chunking import count_tokens
from app.settings import Settings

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
            "max_tokens": max_output_tokens,
            "temperature": 0,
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
                for line in response.iter_lines():
                    piece, chunk_usage = _event(line)
                    if piece:
                        yield piece
                    if chunk_usage is not None:
                        usage = chunk_usage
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


def _event(line: str) -> tuple[str, Usage | None]:
    if not line or line.startswith(":"):
        return "", None
    if line.startswith("data:"):
        line = line[5:].strip()
    if line == "[DONE]" or not line:
        return "", None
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
        return "", usage
    delta = choices[0].get("delta") or {}
    return str(delta.get("content") or ""), usage
