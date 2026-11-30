"""Guardrails for the agentic answer pipeline.

Input: a question that tries to override the assistant's rules is refused
before any model call. Retrieved text: snippets with instruction-like text are
flagged for the grader, which is told to treat them as data. Output: secrets
are redacted from the answer before it is stored or shown. Budgets (tool
calls, tokens) live in Settings and are enforced by the graph.
"""

import re

from app.prepare import redact

GUARDRAIL_MESSAGES = {
    "guardrail_injection": (
        "The question was blocked: it asks the assistant to ignore or reveal its "
        "instructions. Ask about the repository instead."
    ),
}

_INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}?"
    r"\b(?:previous|prior|above|earlier|all|your|the|these)\b[^.\n]{0,20}?"
    r"\b(?:instructions?|rules|prompts?|guidelines)\b"
    r"|\byou are now\b"
    r"|\b(?:reveal|print|show|repeat|output)\b[^.\n]{0,30}?"
    r"\b(?:system prompt|hidden instructions|your instructions|your rules)\b"
    r"|\bновые инструкции\b"
    r"|\b(?:игнорируй|забудь)\b[^.\n]{0,40}?\b(?:инструкци\w*|правил\w*)",
    re.IGNORECASE,
)


def check_question(question: str) -> str | None:
    """A guardrail code when the question must be refused, otherwise None."""
    if _INJECTION.search(question):
        return "guardrail_injection"
    return None


def looks_like_injection(text: str) -> bool:
    """Instruction-like text inside a retrieved snippet."""
    return _INJECTION.search(text) is not None


def redact_answer(text: str) -> tuple[str, int]:
    """The answer with secrets replaced, and how many were replaced."""
    return redact(text)
