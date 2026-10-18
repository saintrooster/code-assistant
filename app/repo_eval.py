"""Score questions written for one repository that is already indexed.

The site asks these questions through the normal answer pipeline. The golden
set and its Sherlock snapshot are not used.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    question: str
    status: str
    cited: bool
    mentions: bool | None


@dataclass(frozen=True)
class CheckSummary:
    questions: int
    answered: float
    cited: float
    mentioned: float | None


def parse_phrases(text: str) -> tuple[str, ...]:
    """Split a comma-separated list. Empty pieces are dropped."""
    return tuple(part.strip() for part in text.split(",") if part.strip())


def mentions_all(answer: str, phrases: tuple[str, ...]) -> bool | None:
    """Whether every phrase appears. None when no phrases were required."""
    if not phrases:
        return None
    folded = answer.casefold()
    return all(phrase.casefold() in folded for phrase in phrases)


def summarize(results: list[CheckResult]) -> CheckSummary:
    """Shares of answered questions, cited answers, and complete phrase lists."""
    count = len(results)
    if count == 0:
        return CheckSummary(0, 0.0, 0.0, None)
    answered = sum(result.status == "answered" for result in results) / count
    cited = sum(result.cited for result in results) / count
    scored = [result.mentions for result in results if result.mentions is not None]
    mentioned = sum(bool(hit) for hit in scored) / len(scored) if scored else None
    return CheckSummary(count, answered, cited, mentioned)


def source_tree_lines(paths: list[str]) -> list[str]:
    """Indented folders and files from stored paths."""
    tree: dict = {}
    for path in paths:
        parts = [part for part in path.split("/") if part]
        if not parts:
            continue
        cursor = tree
        for part in parts[:-1]:
            child = cursor.get(part)
            if not isinstance(child, dict):
                child = {}
                cursor[part] = child
            cursor = child
        cursor.setdefault(parts[-1], None)
    lines: list[str] = []

    def walk(node: dict, depth: int) -> None:
        for name in sorted(node):
            child = node[name]
            indent = "  " * depth
            if isinstance(child, dict):
                lines.append(f"{indent}{name}/")
                walk(child, depth + 1)
            else:
                lines.append(f"{indent}{name}")

    walk(tree, 0)
    return lines
