"""Plain-language descriptions of code chunks, written at index time."""

import json

from app.describe import (
    DescribeItem,
    Describer,
    describable,
    parse_descriptions,
)
from app.providers import FakeLLM, LLMError, Usage


def _item(index: int, path: str = "pkg/core.py") -> DescribeItem:
    return DescribeItem(
        key=index,
        path=path,
        start_line=index,
        end_line=index + 3,
        symbol_name=f"part_{index}",
        text=f"def part_{index}():\n    return {index}\n",
    )


def test_parse_reads_numbered_descriptions_around_extra_text() -> None:
    raw = 'Here you go:\n{"descriptions": [{"n": 1, "text": " Reads the config. "}, {"n": 2, "text": "Writes the report."}]}\n'
    assert parse_descriptions(raw, 2) == {
        1: "Reads the config.",
        2: "Writes the report.",
    }


def test_parse_drops_numbers_outside_the_batch_and_empty_text() -> None:
    raw = json.dumps(
        {
            "descriptions": [
                {"n": 0, "text": "zero"},
                {"n": 2, "text": ""},
                {"n": 3, "text": "three"},
                {"n": 9, "text": "nine"},
            ]
        }
    )
    assert parse_descriptions(raw, 3) == {3: "three"}


def test_parse_of_text_that_is_not_json_is_empty() -> None:
    assert parse_descriptions("I cannot help with that.", 4) == {}
    assert parse_descriptions('{"descriptions": "none"}', 4) == {}


def test_only_code_outside_tests_is_described() -> None:
    assert describable("code", "pkg/core.py")
    assert not describable("documentation", "docs/guide.md")
    assert not describable("code", "tests/test_core.py")
    assert not describable("code", "pkg/tests/test_core.py")


class _ScriptedLLM:
    """Answers each prompt with the descriptions of the chunks it lists."""

    def __init__(self, fail_on: set[int] | None = None) -> None:
        self.calls = 0
        self.fail_on = fail_on or set()

    def stream(self, prompt: str, max_output_tokens: int):
        self.calls += 1
        if self.calls in self.fail_on:
            raise LLMError("unavailable", "down", retryable=True)
        count = prompt.count("### Chunk ")
        answer = json.dumps(
            {
                "descriptions": [
                    {"n": n, "text": f"call {self.calls} chunk {n}"}
                    for n in range(1, count + 1)
                ]
            }
        )
        yield answer
        return Usage(model="fake", input_tokens=100, output_tokens=10)


def test_describer_sends_batches_of_eight_and_maps_answers_back() -> None:
    llm = _ScriptedLLM()
    result = Describer(llm, concurrency=1).describe([_item(i) for i in range(10)])
    assert llm.calls == 2
    assert len(result.texts) == 10
    assert result.texts[0] == "call 1 chunk 1"
    assert result.texts[9] == "call 2 chunk 2"
    assert result.input_tokens == 200
    assert result.output_tokens == 20
    assert result.failed_batches == 0


def test_a_failed_batch_leaves_its_chunks_without_descriptions() -> None:
    llm = _ScriptedLLM(fail_on={1})
    result = Describer(llm, concurrency=1).describe([_item(i) for i in range(10)])
    assert set(result.texts) == {8, 9}
    assert result.failed_batches == 1


def test_prompt_names_the_chunk_place_and_code() -> None:
    llm = FakeLLM('{"descriptions": [{"n": 1, "text": "Returns one."}]}')
    result = Describer(llm, concurrency=1).describe([_item(1)])
    assert result.texts == {1: "Returns one."}
    assert "### Chunk 1: pkg/core.py:1-4 part_1" in llm.prompts[0]
    assert "return 1" in llm.prompts[0]
