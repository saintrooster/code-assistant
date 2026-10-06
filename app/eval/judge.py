"""Fixed judge prompt. Temperature stays 0 because the LLM client already sends it."""

from collections.abc import Generator

JUDGE_PROMPT_VERSION = "judge-1"


def judge_prompt(claim: str, cited: str) -> str:
    return (
        f"Judge prompt {JUDGE_PROMPT_VERSION}.\n"
        "You see one claim and the cited lines. "
        "Reply with exactly one of: supported, partially supported, not supported.\n"
        f"Claim: {claim}\n"
        f"Cited lines:\n{cited}\n"
    )


def parse_verdict(text: str) -> str:
    lowered = text.lower()
    if "not supported" in lowered or "unsupported" in lowered:
        return "not_supported"
    if "partial" in lowered:
        return "partial"
    if "supported" in lowered:
        return "supported"
    return "not_supported"


def judge_claim(llm, claim: str, cited: str) -> str:
    """Ask the model. The prompt is not the answer prompt."""
    parts: list[str] = []
    stream: Generator[str, None, object] = llm.stream(judge_prompt(claim, cited), 32)
    while True:
        try:
            parts.append(next(stream))
        except StopIteration:
            break
    return parse_verdict("".join(parts))


def agreement(expected: list[str], actual: list[str]) -> float:
    if not expected or len(expected) != len(actual):
        return 0.0
    same = sum(left == right for left, right in zip(expected, actual, strict=True))
    return same / len(expected)
