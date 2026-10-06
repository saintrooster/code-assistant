"""Numbered lines for source inspection. The same text is shown in the API and the page."""


def numbered_excerpt(
    text: str, start: int | None, end: int | None, context: int
) -> tuple[str, int, int]:
    """Clamp the range to the file and include a few lines of context on each side."""
    lines = text.splitlines()
    total = max(len(lines), 1)
    first = 1 if start is None else start
    last = total if end is None else end
    first = min(max(first, 1), total)
    last = min(max(last, first), total)
    view_from = max(1, first - context)
    view_to = min(total, last + context)
    numbered = [
        f"{number}|{lines[number - 1]}" if number <= len(lines) else f"{number}|"
        for number in range(view_from, view_to + 1)
    ]
    return "\n".join(numbered) + "\n", first, last
