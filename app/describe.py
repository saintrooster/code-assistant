"""Plain-language descriptions of code chunks, written once at index time.

Questions are asked in plain language, and so is documentation, so vector
search tends to rank documentation above the code a question is about. A
one- or two-sentence description of each code chunk gives the search a
plain-language text to match. Retrieval searches the description vectors as
a second semantic list (app/ask.py). Tests and documentation are not
described.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

from app.providers import LLMError

DESCRIBE_PROMPT_VERSION = "1"
BATCH_SIZE = 8
MAX_CHUNK_CHARS = 6_000
MAX_OUTPUT_TOKENS = 1_500

PROMPT = """Below are code chunks from one repository. For each chunk, write one or two plain-English sentences that say what the code does and when it runs, the way a user of the program would ask about it. Name command-line flags, settings, files and user-visible behaviour it handles. Do not list identifiers and do not repeat the code. If a chunk is only imports or constants, say what they are for.

Answer with JSON only: {{"descriptions": [{{"n": <chunk number>, "text": "<description>"}}, ...]}}

{chunks}"""


@dataclass(frozen=True)
class DescribeItem:
    key: Hashable
    path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    text: str


@dataclass
class DescribeResult:
    texts: dict = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    failed_batches: int = 0


def describable(chunk_kind: str, path: str) -> bool:
    """Code outside the tests directories."""
    normalized = path.replace("\\", "/")
    in_tests = normalized.startswith("tests/") or "/tests/" in f"/{normalized}"
    return chunk_kind == "code" and not in_tests


def batch_prompt(items: Sequence[DescribeItem]) -> str:
    parts = []
    for number, item in enumerate(items, start=1):
        body = item.text
        if len(body) > MAX_CHUNK_CHARS:
            body = body[:MAX_CHUNK_CHARS] + "\n..."
        header = f"### Chunk {number}: {item.path}:{item.start_line}-{item.end_line}"
        if item.symbol_name:
            header += f" {item.symbol_name}"
        parts.append(f"{header}\n{body}")
    return PROMPT.format(chunks="\n\n".join(parts))


def parse_descriptions(raw: str, count: int) -> dict[int, str]:
    """Chunk number to description. Anything unreadable is left out."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match is None:
        return {}
    try:
        items = json.loads(match.group(0)).get("descriptions")
    except (json.JSONDecodeError, AttributeError):
        return {}
    if not isinstance(items, list):
        return {}
    found: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        text = str(item.get("text") or "").strip()
        if 1 <= number <= count and text:
            found[number] = text
    return found


class Describer:
    """Describes chunks in batches with the answer model."""

    def __init__(self, llm, *, concurrency: int = 8) -> None:
        self._llm = llm
        self._concurrency = max(1, concurrency)

    def describe(self, items: Sequence[DescribeItem]) -> DescribeResult:
        batches = [
            list(items[start : start + BATCH_SIZE])
            for start in range(0, len(items), BATCH_SIZE)
        ]
        result = DescribeResult()
        with concurrent.futures.ThreadPoolExecutor(self._concurrency) as pool:
            for batch, outcome in zip(
                batches, pool.map(self._one, batches), strict=True
            ):
                if outcome is None:
                    result.failed_batches += 1
                    continue
                found, usage = outcome
                for number, text in found.items():
                    result.texts[batch[number - 1].key] = text
                if usage is not None:
                    result.input_tokens += usage.input_tokens
                    result.output_tokens += usage.output_tokens
        return result

    def _one(self, batch: list[DescribeItem]):
        pieces: list[str] = []
        usage = None
        try:
            stream = self._llm.stream(batch_prompt(batch), MAX_OUTPUT_TOKENS)
            while True:
                try:
                    pieces.append(next(stream))
                except StopIteration as stopped:
                    usage = stopped.value
                    break
        except LLMError:
            return None
        return parse_descriptions("".join(pieces), len(batch)), usage
