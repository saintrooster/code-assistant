"""Task 2: chunker and repository map.

Splits scanned files into chunks with exact line ranges, and builds a short
outline of the whole repository.

The file is read top to bottom:
  1. The Chunk model and small text helpers
  2. Cutting long spans into windows
  3. Code: functions and classes found with tree-sitter
  4. Documentation: Markdown and reStructuredText headings
  5. chunk_file: the main function
  6. build_repo_map: the repository outline
"""

import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from pydantic import BaseModel
from tree_sitter import Language, Node, Parser

from app.scanner import ScannedFile

MAX_CHUNK_TOKENS = 800
WINDOW_LINES = 80
WINDOW_OVERLAP = 10

MAX_MAP_TOKENS = 2_000
MAX_README_TOKENS = 300
MAX_DIRECTORY_DEPTH = 4
LARGE_DIRECTORY_FILES = 20

# ---------------------------------------------------------------------------
# 1. The Chunk model and small text helpers
# ---------------------------------------------------------------------------

SymbolKind = Literal["function", "class", "method"]


class Chunk(BaseModel):
    """One piece of a file. `text` is exactly lines start_line..end_line (1-based)."""

    path: str
    ordinal: int
    chunk_kind: Literal["code", "documentation"]
    symbol_name: str | None = None
    symbol_kind: SymbolKind | None = None
    section_title: str | None = None
    start_line: int
    end_line: int
    text: str
    token_count: int
    identifiers: str


@dataclass
class Span:
    """A line range before it becomes a Chunk."""

    start: int
    end: int
    symbol_name: str | None = None
    symbol_kind: SymbolKind | None = None
    section_title: str | None = None


def count_tokens(text: str) -> int:
    """The one token counter of the project: about four characters per token.

    Later tasks that budget prompts must use this too, so all limits agree.
    """
    return (len(text) + 3) // 4


def split_identifiers(text: str) -> str:
    """Split names into lowercase words: create_agent -> "create agent",
    StateGraph -> "state graph", HTTPClient -> "http client"."""
    words: list[str] = []
    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        for piece in name.split("_"):
            piece = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", piece)
            piece = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", piece)
            words.extend(piece.split())
    return " ".join(word.lower() for word in words)


def split_lines(text: str) -> list[str]:
    """Lines of a file. A trailing newline does not add an empty last line."""
    if not text:
        return []
    lines = text.split("\n")
    if text.endswith("\n"):
        lines.pop()
    return lines


def lines_text(lines: list[str], start: int, end: int) -> str:
    return "\n".join(lines[start - 1 : end])


def has_content(lines: list[str], start: int, end: int) -> bool:
    return any(line.strip() for line in lines[start - 1 : end])


def fits(lines: list[str], start: int, end: int) -> bool:
    return count_tokens(lines_text(lines, start, end)) <= MAX_CHUNK_TOKENS


# ---------------------------------------------------------------------------
# 2. Cutting long spans into windows
# ---------------------------------------------------------------------------


def make_windows(
    lines: list[str], start: int, end: int, fences: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """80-line windows with 10 lines of overlap, each within the token cap.

    `fences` are Markdown code blocks (first line, last line). A window never
    starts or ends inside one, unless the block alone is over the cap.
    """
    whole_fences = [
        (a, b) for a, b in fences if b >= start and a <= end and fits(lines, a, b)
    ]

    def fence_at(line: int) -> tuple[int, int] | None:
        return next(((a, b) for a, b in whole_fences if a <= line <= b), None)

    windows: list[tuple[int, int]] = []
    pos = start
    while pos <= end:
        last = min(pos + WINDOW_LINES - 1, end)

        # Don't cut a code block: take all of it if it fits, or stop before it.
        fence = fence_at(pos)
        if fence is not None:
            last = fence[1]
        else:
            for a, b in whole_fences:
                if pos < a <= last < b:
                    last = b if fits(lines, pos, b) else a - 1
                    break
        last = min(last, end)

        # Shrink until the window fits the token cap.
        while last > pos and not fits(lines, pos, last):
            last -= 1
            fence = fence_at(last)
            if fence is not None:
                last = fence[0] - 1 if fence[0] > pos else fence[1]
                break
        last = max(last, pos)

        windows.append((pos, last))
        if last >= end:
            break

        # The next window starts 10 lines back, but never inside a code block.
        next_pos = last - WINDOW_OVERLAP + 1
        if next_pos <= pos:
            next_pos = last + 1
        fence = next(((a, b) for a, b in whole_fences if a < next_pos <= b), None)
        pos = fence[1] + 1 if fence else next_pos
    return windows


def split_span(
    lines: list[str],
    span: Span,
    always_window: bool,
    fences: list[tuple[int, int]] | None = None,
) -> list[Span]:
    """Keep a span whole if it fits; otherwise cut it into windows with the same name.

    With always_window=True (plain files) a span longer than 80 lines is cut too.
    """
    if span.start > span.end:
        return []
    short = span.end - span.start + 1 <= WINDOW_LINES
    if fits(lines, span.start, span.end) and (short or not always_window):
        return [span]
    return [
        Span(a, b, span.symbol_name, span.symbol_kind, span.section_title)
        for a, b in make_windows(lines, span.start, span.end, fences or [])
    ]


# ---------------------------------------------------------------------------
# 3. Code: functions and classes found with tree-sitter
# ---------------------------------------------------------------------------

PARSERS = {
    "python": Parser(Language(tree_sitter_python.language())),
    "javascript": Parser(Language(tree_sitter_javascript.language())),
    "typescript": Parser(Language(tree_sitter_typescript.language_typescript())),
    "tsx": Parser(Language(tree_sitter_typescript.language_tsx())),
}
PARSER_BY_EXTENSION = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}

FUNCTION_NODES = {
    "function_declaration",
    "function_definition",
    "function_expression",
    "generator_function",
    "generator_function_declaration",
}
CLASS_NODES = {
    "abstract_class_declaration",
    "class",
    "class_declaration",
    "class_definition",
}
METHOD_NODES = {"abstract_method_signature", "function_definition", "method_definition"}
FUNCTION_VALUES = {
    "arrow_function",
    "function",
    "function_expression",
    "generator_function",
}
VARIABLE_NODES = {"lexical_declaration", "variable_declaration"}


def node_lines(node: Node) -> tuple[int, int]:
    """1-based first and last line of a tree-sitter node."""
    start = node.start_point.row + 1
    end_row = node.end_point.row
    # A node that ends at column 0 really ended on the line before.
    if node.end_point.column == 0 and end_row > node.start_point.row:
        end_row -= 1
    return start, max(end_row + 1, start)


def node_name(node: Node) -> str | None:
    name = node.child_by_field_name("name")
    return name.text.decode() if name is not None and name.text else None


def unwrap(node: Node) -> Node:
    """Look inside `export ...` and `@decorator` wrappers to find the real definition."""
    if node.type == "export_statement":
        node = (
            node.child_by_field_name("declaration")
            or node.child_by_field_name("value")
            or node
        )
    if node.type == "decorated_definition":
        node = node.child_by_field_name("definition") or node
    return node


def arrow_function_name(node: Node) -> str | None:
    """`const helper = () => ...` counts as a function named helper."""
    if node.type not in VARIABLE_NODES:
        return None
    declarators = [
        child for child in node.named_children if child.type == "variable_declarator"
    ]
    if len(declarators) != 1:
        return None
    value = declarators[0].child_by_field_name("value")
    if value is None or value.type not in FUNCTION_VALUES:
        return None
    return node_name(declarators[0])


def class_spans(
    outer: Node, definition: Node, name: str, lines: list[str]
) -> list[Span]:
    """The whole class if it fits; otherwise one span per method, named Class.method."""
    start, end = node_lines(outer)
    if fits(lines, start, end):
        return [Span(start, end, name, "class")]

    body = definition.child_by_field_name("body")
    members: list[Span] = []
    for child in body.named_children if body is not None else []:
        inner = unwrap(child)
        member_name = node_name(inner)
        if inner.type in CLASS_NODES:
            members.extend(
                class_spans(child, inner, f"{name}.{member_name or 'Class'}", lines)
            )
        elif inner.type in METHOD_NODES and member_name:
            a, b = node_lines(child)
            members.append(Span(a, b, f"{name}.{member_name}", "method"))
    return members or [Span(start, end, name, "class")]


def find_symbols(text: str, parser_name: str, lines: list[str]) -> list[Span] | None:
    """Top-level functions and classes, or None if the file has a syntax error."""
    tree = PARSERS[parser_name].parse(text.encode())
    if tree.root_node.has_error:
        return None

    symbols: list[Span] = []
    for node in tree.root_node.named_children:
        definition = unwrap(node)
        start, end = node_lines(node)
        if definition.type in CLASS_NODES:
            name = node_name(definition) or "default"
            symbols.extend(class_spans(node, definition, name, lines))
        elif definition.type in FUNCTION_NODES:
            symbols.append(
                Span(start, end, node_name(definition) or "default", "function")
            )
        elif name := arrow_function_name(definition):
            symbols.append(Span(start, end, name, "function"))
    return symbols


def fill_gaps(symbols: list[Span], lines: list[str]) -> list[Span]:
    """Symbols in order, plus one span for the code between them (imports, constants)."""
    spans: list[Span] = []
    cursor = 1
    for symbol in sorted(symbols, key=lambda span: (span.start, span.end)):
        if symbol.start > cursor and has_content(lines, cursor, symbol.start - 1):
            spans.append(Span(cursor, symbol.start - 1))
        start = max(symbol.start, cursor)
        if start <= symbol.end:
            spans.append(
                Span(start, symbol.end, symbol.symbol_name, symbol.symbol_kind)
            )
            cursor = symbol.end + 1
    if cursor <= len(lines) and has_content(lines, cursor, len(lines)):
        spans.append(Span(cursor, len(lines)))
    return spans


# ---------------------------------------------------------------------------
# 4. Documentation: Markdown and reStructuredText headings
# ---------------------------------------------------------------------------

ATX_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
SETEXT_UNDERLINE = re.compile(r"^(=+|-+)[ \t]*$")
FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def find_fences(lines: list[str]) -> list[tuple[int, int]]:
    """Fenced code blocks (```), as (first line, last line)."""
    fences: list[tuple[int, int]] = []
    opened_at: int | None = None
    marker = ""
    for number, line in enumerate(lines, start=1):
        if opened_at is None:
            match = FENCE_OPEN.match(line)
            if match:
                opened_at, marker = number, match.group(1)
        elif line.strip().startswith(marker) and set(line.strip()) == {marker[0]}:
            fences.append((opened_at, number))
            opened_at = None
    if opened_at is not None:
        fences.append((opened_at, len(lines)))
    return fences


def markdown_headings(lines: list[str], fences: list[tuple[int, int]]) -> list[tuple]:
    """(line, level, title) for `# Title` and underlined (=== / ---) headings."""
    in_fence = {line for a, b in fences for line in range(a, b + 1)}
    headings = []
    for number, line in enumerate(lines, start=1):
        if number in in_fence:
            continue
        atx = ATX_HEADING.match(line)
        if atx:
            headings.append((number, len(atx.group(1)), atx.group(2).strip()))
        elif SETEXT_UNDERLINE.match(line) and number > 1 and number - 1 not in in_fence:
            title = lines[number - 2]
            if (
                title.strip()
                and not title[0].isspace()
                and not ATX_HEADING.match(title)
            ):
                level = 1 if line.startswith("=") else 2
                headings.append((number - 1, level, title.strip()))
    return headings


def rst_adornment(line: str) -> str | None:
    """The character of an RST underline like "=====", or None."""
    line = line.rstrip()
    if (
        len(line) < 3
        or line != line.lstrip()
        or len(set(line)) != 1
        or line[0].isalnum()
    ):
        return None
    return line[0]


def rst_headings(lines: list[str]) -> list[tuple]:
    """(line, level, title). The first adornment character seen is level 1, and so on."""

    def is_title(line: str) -> bool:
        return (
            bool(line.strip()) and not line[0].isspace() and rst_adornment(line) is None
        )

    found = []
    i = 0
    while i < len(lines):
        char = rst_adornment(lines[i])
        overlined = (
            char
            and i + 2 < len(lines)
            and rst_adornment(lines[i + 2]) == char
            and is_title(lines[i + 1])
            and len(lines[i].strip()) >= len(lines[i + 1].strip())
        )
        if overlined:
            found.append((i + 1, "over" + char, lines[i + 1].strip()))
            i += 3
            continue
        underlined = (
            char
            and i > 0
            and is_title(lines[i - 1])
            and len(lines[i].strip()) >= len(lines[i - 1].strip())
        )
        if underlined:
            found.append((i, char, lines[i - 1].strip()))
        i += 1

    levels: dict[str, int] = {}
    return [
        (line, levels.setdefault(style, len(levels) + 1), title)
        for line, style, title in found
    ]


def heading_sections(headings: list[tuple], line_count: int) -> list[Span]:
    """One span per heading, titled with the heading path: "Guide > Setup"."""
    if not headings:
        return [Span(1, line_count)]
    spans: list[Span] = []
    if headings[0][0] > 1:
        spans.append(Span(1, headings[0][0] - 1))
    path: list[tuple[int, str]] = []
    for i, (line, level, title) in enumerate(headings):
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else line_count
        title_path = " > ".join(part for _, part in path if part)
        spans.append(Span(line, end, section_title=title_path))
    return spans


# ---------------------------------------------------------------------------
# 5. chunk_file: the main function
# ---------------------------------------------------------------------------


def chunk_file(file: ScannedFile) -> list[Chunk]:
    """Split one scanned file into chunks. Every non-empty line ends up in a chunk."""
    lines = split_lines(file.text)
    if not lines:
        return []
    whole_file = Span(1, len(lines))
    parser_name = PARSER_BY_EXTENSION.get(PurePosixPath(file.path).suffix.lower())

    if parser_name is not None:
        symbols = find_symbols(file.text, parser_name, lines)
        if symbols is None:  # syntax error: plain windows for this file only
            spans = split_span(lines, whole_file, always_window=True)
        else:
            spans = [
                piece
                for span in fill_gaps(symbols, lines)
                for piece in split_span(lines, span, always_window=False)
            ]
    elif file.language in ("markdown", "restructuredtext"):
        fences = find_fences(lines) if file.language == "markdown" else []
        if file.language == "markdown":
            headings = markdown_headings(lines, fences)
        else:
            headings = rst_headings(lines)
        spans = [
            piece
            for section in heading_sections(headings, len(lines))
            if has_content(lines, section.start, section.end)
            for piece in split_span(lines, section, always_window=False, fences=fences)
        ]
    else:
        spans = split_span(lines, whole_file, always_window=True)

    chunks = []
    for ordinal, span in enumerate(spans):
        text = lines_text(lines, span.start, span.end)
        chunks.append(
            Chunk(
                path=file.path,
                ordinal=ordinal,
                chunk_kind=file.file_kind,
                symbol_name=span.symbol_name,
                symbol_kind=span.symbol_kind,
                section_title=span.section_title,
                start_line=span.start,
                end_line=span.end,
                text=text,
                token_count=count_tokens(text),
                identifiers=split_identifiers(text),
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# 6. build_repo_map: the repository outline
# ---------------------------------------------------------------------------


def build_repo_map(files: list[ScannedFile], chunks: list[Chunk]) -> str:
    """A short outline: folder tree, symbols per file, and the README opening.

    At most 2,000 tokens, and the same input always gives the same text.
    When it is too long, the README is cut first, then symbols, then the tree.
    """
    tree = directory_tree(files)
    symbols = symbol_list(files, chunks)
    readme = readme_opening(files)

    readme = keep_what_fits(readme, lambda part: join_map(tree, symbols, part))
    symbols = keep_what_fits(symbols, lambda part: join_map(tree, part, readme))
    tree = keep_what_fits(tree, lambda part: join_map(part, symbols, readme))
    return join_map(tree, symbols, readme)


def join_map(tree: str, symbols: str, readme: str) -> str:
    parts = []
    if tree:
        parts.append("Directory:\n" + tree)
    if symbols:
        parts.append("Symbols:\n" + symbols)
    if readme:
        parts.append("README:\n" + readme)
    return "\n\n".join(parts)


def keep_what_fits(part: str, render) -> str:
    """The longest beginning of `part` (whole lines) for which the map fits the budget."""
    lines = part.split("\n") if part else []
    # Binary search for the number of lines to keep: fast even for thousands of lines.
    low, high = 0, len(lines)
    while low < high:
        middle = (low + high + 1) // 2
        if count_tokens(render("\n".join(lines[:middle]))) <= MAX_MAP_TOKENS:
            low = middle
        else:
            high = middle - 1
    return "\n".join(lines[:low])


def directory_tree(files: list[ScannedFile]) -> str:
    """Folders to depth 4. Big folders (over 20 files) and deeper ones show a count."""
    root: dict = {}
    for file in files:
        node = root
        *folders, name = file.path.split("/")
        for folder in folders:
            node = node.setdefault(folder + "/", {})
        node[name] = None

    def count_files(node: dict) -> int:
        return sum(
            1 if child is None else count_files(child) for child in node.values()
        )

    def render(node: dict, depth: int, indent: str) -> list[str]:
        out = []
        for name in sorted(node, key=lambda key: key.rstrip("/")):
            child = node[name]
            if child is None:
                out.append(indent + name)
                continue
            total = count_files(child)
            if depth + 1 > MAX_DIRECTORY_DEPTH or total > LARGE_DIRECTORY_FILES:
                out.append(
                    f"{indent}{name} ({total} {'file' if total == 1 else 'files'})"
                )
            else:
                out.append(indent + name)
                out.extend(render(child, depth + 1, indent + "  "))
        return out

    return "\n".join(render(root, 0, ""))


def symbol_list(files: list[ScannedFile], chunks: list[Chunk]) -> str:
    """`path: Name1, Name2` per file, starting with the folders that have the most files."""

    def top_folder(path: str) -> str:
        return path.split("/", 1)[0] if "/" in path else ""

    files_per_folder: dict[str, int] = {}
    for file in files:
        folder = top_folder(file.path)
        files_per_folder[folder] = files_per_folder.get(folder, 0) + 1

    names_per_path: dict[str, list[str]] = {}
    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line, c.ordinal)):
        if not chunk.symbol_name:
            continue
        # A class split into methods still shows up once, by its class name.
        name = chunk.symbol_name.split(".", 1)[0]
        names = names_per_path.setdefault(chunk.path, [])
        if name not in names:
            names.append(name)

    order = sorted(
        names_per_path, key=lambda p: (-files_per_folder.get(top_folder(p), 0), p)
    )
    return "\n".join(f"{path}: {', '.join(names_per_path[path])}" for path in order)


def readme_opening(files: list[ScannedFile]) -> str:
    """The first section of the root README, at most 300 tokens."""
    readmes = [
        file
        for file in files
        if "/" not in file.path and PurePosixPath(file.path.lower()).stem == "readme"
    ]
    preference = [".md", ".markdown", ".rst", ".txt"]
    readmes = [
        file
        for file in readmes
        if PurePosixPath(file.path.lower()).suffix in preference
    ]
    if not readmes:
        return ""
    readmes.sort(
        key=lambda f: (preference.index(PurePosixPath(f.path.lower()).suffix), f.path)
    )
    chunks = chunk_file(readmes[0])
    if not chunks:
        return ""

    first_title = next(
        (chunk.section_title for chunk in chunks if chunk.section_title), None
    )
    pieces = []
    for chunk in chunks:
        if first_title is not None and chunk.section_title not in (None, first_title):
            break
        pieces.append(chunk.text)
        if first_title is None:
            break
    text = "\n".join(pieces)

    # Cut to the token limit, preferably at a line break.
    if count_tokens(text) > MAX_README_TOKENS:
        text = text[: MAX_README_TOKENS * 4 - 3]
        if "\n" in text:
            text = text[: text.rfind("\n")]
    return text
