"""Tests for app/pipeline/chunking.py (task 2).

The sample files live in the SAMPLES dictionary below instead of a folder.
"""

import pytest

from app.prepare import (
    MAX_CHUNK_TOKENS,
    MAX_MAP_TOKENS,
    MAX_README_TOKENS,
    WINDOW_LINES,
    WINDOW_OVERLAP,
    Chunk,
    ScannedFile,
    build_repo_map,
    chunk_file,
    file_type,
    split_identifiers,
    split_lines,
)
from app.settings import count_tokens

# ---------------------------------------------------------------------------
# Sample files
# ---------------------------------------------------------------------------


def big_python_class() -> str:
    methods = "".join(
        f"    def method_{i:02d}(self, value):\n"
        f'        """Do a unit of work for item {i}."""\n'
        f"        result = str(value).strip()\n"
        f'        result = result.replace(" ", "_")\n'
        f"        return result\n\n"
        for i in range(40)
    )
    return (
        'class Worker:\n    """Run the queued jobs."""\n\n    limit = 10\n\n' + methods
    )


def big_script_class(typed: bool) -> str:
    kind = ": string" if typed else ""
    methods = "".join(
        f"  method_{i:02d}(value{kind}){kind} {{\n"
        f"    const result = String(value).trim();\n"
        f'    return result + " item {i}";\n'
        f"  }}\n\n"
        for i in range(40)
    )
    return "export class Worker {\n  limit = 10;\n\n" + methods + "}\n"


def long_python_function() -> str:
    steps = "".join(
        f'    step_{i} = name + " processing item number {i} in the pipeline"\n'
        for i in range(200)
    )
    return (
        'def create_agent(name):\n    """Build an agent from the requested name."""\n'
        + steps
        + "    return name\n"
    )


def long_markdown_section() -> str:
    before = [
        f"Paragraph {i} explains one small part of the indexing guide."
        for i in range(120)
    ]
    after = [
        f"Closing paragraph {i} follows the example and adds detail."
        for i in range(120)
    ]
    code = [
        "",
        "```python",
        "# Not a heading",
        "def example():",
        "    return 1",
        "```",
        "",
    ]
    return "\n".join(["# Guide", "", *before, *code, *after]) + "\n"


SAMPLES = {
    "symbols.py": '''"""Module overview."""

import os

VALUE = 1


def create_agent(name):
    def hidden(value):
        return value

    return hidden(name)


class StateGraph:
    def add_node(self, name):
        return name


@trace
def wrapped():
    return VALUE
''',
    "syntax_error.py": "def broken(:\n    pass\n\n\ndef create_agent():\n    return 1\n",
    "large_class.py": big_python_class(),
    "long_function.py": long_python_function(),
    "symbols.ts": """import { missing } from "./missing";

export interface Options {
  name: string;
}

export function createAgent(name: string): string {
  return name;
}

export class Box {
  run(): string {
    return "ok";
  }
}

export const helper = (name: string): string => name;
""",
    "syntax_error.ts": (
        "export function broken( {\n  return 1;\n}\n\n"
        'export function createAgent(): string {\n  return "ok";\n}\n'
    ),
    "large_class.ts": big_script_class(typed=True),
    "component.tsx": """export function Widget(): JSX.Element {
  return <div>Hello</div>;
}

export class View {
  render(): JSX.Element {
    return <span>View</span>;
  }
}
""",
    "symbols.js": """import value from "./value";

export function createAgent(name) {
  return name;
}

export class Box {
  run() {
    return "ok";
  }
}

const helper = () => "ok";
""",
    "syntax_error.js": (
        "function broken( {\n  return 1;\n}\n\n"
        'export function createAgent() {\n  return "ok";\n}\n'
    ),
    "large_class.js": big_script_class(typed=False),
    "component.jsx": "export function Widget() {\n  return <div>Hello</div>;\n}\n",
    "module.mjs": "export function createAgent(name) {\n  return name;\n}\n",
    "module.cjs": (
        "function createAgent(name) {\n  return name;\n}\n\nmodule.exports = { createAgent };\n"
    ),
    "nested.md": """Persistence
===========

Intro under the title.

## Checkpointers

How state is saved.

### Memory

In-process store.
""",
    "fence.md": """# Example

Text before the example.

```python
# Not a heading

def example():
    return 1
```

Text after the example.
""",
    "oversized.md": long_markdown_section(),
    "sections.rst": """=====
Title
=====

Opening paragraph.

Section
-------

Section body.

Subsection
~~~~~~~~~~

Subsection body.
""",
    "notes.txt": "Plain notes.\n\nThey have no headings, so they fall back to line windows.\n",
    "main.go": 'package main\n\nimport "fmt"\n\nfunc main() {\n\tfmt.Println("hello")\n}\n',
}


def make_file(path: str, text: str) -> ScannedFile:
    kind, language = file_type(path) or ("code", "text")
    return ScannedFile(
        path=path,
        text=text,
        file_kind=kind,
        language=language,
        byte_size=len(text.encode()),
        line_count=len(split_lines(text)),
        redaction_count=0,
    )


def chunks_of(name: str) -> list[Chunk]:
    return chunk_file(make_file(name, SAMPLES[name]))


def by_symbol(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {chunk.symbol_name: chunk for chunk in chunks if chunk.symbol_name}


# ---------------------------------------------------------------------------
# The main rule: chunk text equals its lines, and no line is lost
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_chunks_match_their_lines_and_cover_the_file(name) -> None:
    lines = split_lines(SAMPLES[name])
    chunks = chunks_of(name)
    covered: set[int] = set()

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
        assert chunk.token_count == count_tokens(chunk.text)
        if chunk.token_count > MAX_CHUNK_TOKENS:
            assert (
                chunk.start_line == chunk.end_line
            )  # only a single huge line may be over
        covered.update(range(chunk.start_line, chunk.end_line + 1))

    non_empty = {number for number, line in enumerate(lines, start=1) if line.strip()}
    assert non_empty <= covered


# ---------------------------------------------------------------------------
# Code
# ---------------------------------------------------------------------------


def test_python_symbols() -> None:
    chunks = chunks_of("symbols.py")
    found = by_symbol(chunks)

    assert set(found) == {"create_agent", "StateGraph", "wrapped"}
    assert found["create_agent"].symbol_kind == "function"
    assert "def hidden" in found["create_agent"].text
    assert found["StateGraph"].symbol_kind == "class"
    assert "def add_node" in found["StateGraph"].text
    assert found["wrapped"].text.startswith("@trace\n")

    imports = next(chunk for chunk in chunks if "import os" in chunk.text)
    assert imports.symbol_name is None
    assert {"create", "agent"} <= set(found["create_agent"].identifiers.split())


def test_large_python_class_is_split_into_methods() -> None:
    chunks = chunks_of("large_class.py")
    methods = [chunk for chunk in chunks if chunk.symbol_kind == "method"]

    assert [m.symbol_name for m in methods] == [
        f"Worker.method_{i:02d}" for i in range(40)
    ]
    assert all(m.token_count <= MAX_CHUNK_TOKENS for m in methods)
    assert not any(chunk.symbol_kind == "class" for chunk in chunks)
    header = next(chunk for chunk in chunks if chunk.text.startswith("class Worker"))
    assert header.symbol_name is None


def test_long_function_keeps_its_name_in_every_window() -> None:
    named = [chunk for chunk in chunks_of("long_function.py") if chunk.symbol_name]

    assert len(named) > 1
    assert {chunk.symbol_name for chunk in named} == {"create_agent"}
    assert all(chunk.token_count <= MAX_CHUNK_TOKENS for chunk in named)
    assert named[1].start_line <= named[0].end_line  # windows overlap


@pytest.mark.parametrize(
    "name", ["syntax_error.py", "syntax_error.ts", "syntax_error.js"]
)
def test_syntax_error_falls_back_to_windows(name) -> None:
    chunks = chunks_of(name)
    assert chunks
    assert all(chunk.symbol_name is None for chunk in chunks)
    assert any("reateAgent" in c.text or "create_agent" in c.text for c in chunks)


def test_a_broken_file_does_not_affect_others() -> None:
    chunks_of("syntax_error.py")
    assert "create_agent" in by_symbol(chunks_of("symbols.py"))


@pytest.mark.parametrize(
    ("name", "arrow_start"),
    [("symbols.ts", "export const helper"), ("symbols.js", "const helper")],
)
def test_typescript_and_javascript_symbols(name, arrow_start) -> None:
    found = by_symbol(chunks_of(name))

    assert found["createAgent"].symbol_kind == "function"
    assert found["createAgent"].text.startswith("export function")
    assert found["Box"].symbol_kind == "class"
    assert "run(" in found["Box"].text
    assert found["helper"].symbol_kind == "function"
    assert found["helper"].text.startswith(arrow_start)


def test_typescript_interface_is_not_a_symbol() -> None:
    chunk = next(c for c in chunks_of("symbols.ts") if "interface Options" in c.text)
    assert chunk.symbol_name is None


@pytest.mark.parametrize("name", ["component.tsx", "component.jsx"])
def test_components(name) -> None:
    found = by_symbol(chunks_of(name))
    assert found["Widget"].symbol_kind == "function"
    assert "<div>" in found["Widget"].text


def test_tsx_class() -> None:
    assert by_symbol(chunks_of("component.tsx"))["View"].symbol_kind == "class"


@pytest.mark.parametrize("name", ["module.mjs", "module.cjs"])
def test_module_files(name) -> None:
    assert by_symbol(chunks_of(name))["createAgent"].symbol_kind == "function"


@pytest.mark.parametrize("name", ["large_class.ts", "large_class.js"])
def test_large_script_class_is_split_into_methods(name) -> None:
    chunks = chunks_of(name)
    methods = [chunk.symbol_name for chunk in chunks if chunk.symbol_kind == "method"]
    assert methods == [f"Worker.method_{i:02d}" for i in range(40)]
    assert not any(chunk.symbol_kind == "class" for chunk in chunks)


def test_other_languages_use_windows() -> None:
    [chunk] = chunks_of("main.go")
    assert chunk.symbol_name is None
    assert chunk.chunk_kind == "code"
    assert chunk.text.startswith("package main")


def test_long_files_use_overlapping_windows() -> None:
    body = "\n".join(f"line {number}" for number in range(1, 101)) + "\n"
    for path in ("notes.txt", "main.go"):
        first, second = chunk_file(make_file(path, body))
        assert (first.start_line, first.end_line) == (1, WINDOW_LINES)
        assert second.start_line == WINDOW_LINES - WINDOW_OVERLAP + 1
        assert second.end_line == 100


# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------


def test_nested_markdown_headings() -> None:
    chunks = chunks_of("nested.md")

    assert [chunk.section_title for chunk in chunks] == [
        "Persistence",
        "Persistence > Checkpointers",
        "Persistence > Checkpointers > Memory",
    ]
    assert all(chunk.chunk_kind == "documentation" for chunk in chunks)
    assert chunks[0].text.startswith("Persistence\n===")
    assert "In-process store." in chunks[2].text


def test_code_block_is_not_a_heading() -> None:
    [chunk] = chunks_of("fence.md")
    assert chunk.section_title == "Example"
    assert "# Not a heading" in chunk.text
    assert "Text after the example." in chunk.text


def test_long_section_keeps_the_code_block_whole() -> None:
    lines = split_lines(SAMPLES["oversized.md"])
    fence_start = lines.index("```python") + 1
    fence_end = lines.index("```", fence_start) + 1
    chunks = chunks_of("oversized.md")

    assert len(chunks) > 1
    assert {chunk.section_title for chunk in chunks} == {"Guide"}
    assert all(chunk.token_count <= MAX_CHUNK_TOKENS for chunk in chunks)
    assert any(c.start_line <= fence_start and c.end_line >= fence_end for c in chunks)
    for chunk in chunks:
        assert not fence_start < chunk.start_line <= fence_end  # no chunk starts inside
        assert not fence_start <= chunk.end_line < fence_end  # no chunk ends inside


def test_restructuredtext_headings() -> None:
    chunks = chunks_of("sections.rst")

    assert [chunk.section_title for chunk in chunks] == [
        "Title",
        "Title > Section",
        "Title > Section > Subsection",
    ]
    assert chunks[0].text.startswith("=====")
    assert "Subsection body." in chunks[2].text


# ---------------------------------------------------------------------------
# Identifier splitting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("create_agent", "create agent"),
        ("StateGraph", "state graph"),
        ("foo.bar.Baz", "foo bar baz"),
        ("app.StateGraph.create_agent", "app state graph create agent"),
        ("HTTPClient", "http client"),
        ("URLParser", "url parser"),
        ("getHTTPResponse", "get http response"),
        ("IOError", "io error"),
        ("parseURL", "parse url"),
        ("HTTPS", "https"),
        ("__init__", "init"),
    ],
)
def test_split_identifiers(text, expected) -> None:
    assert split_identifiers(text) == expected


# ---------------------------------------------------------------------------
# Repository map
# ---------------------------------------------------------------------------


def symbol_chunk(path: str, name: str, kind: str = "function", line: int = 1) -> Chunk:
    return Chunk(
        path=path,
        ordinal=0,
        chunk_kind="code",
        symbol_name=name,
        symbol_kind=kind,
        start_line=line,
        end_line=line,
        text=f"def {name}():\n    pass",
        token_count=4,
        identifiers=name,
    )


def test_map_collapses_big_and_deep_folders() -> None:
    files = [make_file(f"big/file_{i}.py", "x = 1\n") for i in range(25)]
    files.append(make_file("src/app/api/routes/internal/handler.py", "x = 1\n"))
    files.append(make_file("README.md", "# Title\n\nIntro stays.\n"))

    tree, _, readme = build_repo_map(files, []).partition("\n\nREADME:\n")

    assert "big/ (25 files)" in tree
    assert "file_0.py" not in tree
    assert "internal/ (1 file)" in tree
    assert "handler.py" not in tree
    assert "Intro stays." in readme


def test_map_lists_symbols_from_the_biggest_folder_first() -> None:
    files = [make_file(p, "x = 1\n") for p in ("small/a.py", "big/a.py", "big/b.py")]
    chunks = [symbol_chunk("small/a.py", "Small"), symbol_chunk("big/a.py", "Big")]

    symbols = build_repo_map(files, chunks).split("Symbols:\n", 1)[1]
    assert symbols.index("big/a.py: Big") < symbols.index("small/a.py: Small")


def test_split_class_appears_once_by_class_name() -> None:
    chunks = [
        symbol_chunk("worker.py", f"Worker.m{i}", "method", i + 1) for i in range(2)
    ]
    assert (
        "worker.py: Worker\n"
        in build_repo_map([make_file("worker.py", "x\n")], chunks) + "\n"
    )


def test_map_readme_is_the_first_section_within_300_tokens() -> None:
    readme = "# Title\n\nIntro stays.\n\n## Next\n\n" + "hidden " * 2000
    opening = build_repo_map([make_file("README.md", readme)], []).split(
        "README:\n", 1
    )[1]

    assert "Intro stays." in opening
    assert "hidden" not in opening
    assert count_tokens(opening) <= MAX_README_TOKENS


def test_big_repository_map_fits_and_is_always_the_same() -> None:
    files = [make_file(f"pkg{i // 10}/mod_{i}.py", "x = 1\n") for i in range(400)]
    files.append(make_file("README.md", "# Title\n\n" + "word " * 5000))
    chunks = [
        symbol_chunk(file.path, f"Symbol{i}") for i, file in enumerate(files[:-1])
    ]

    first = build_repo_map(files, chunks)
    second = build_repo_map(list(reversed(files)), list(reversed(chunks)))

    assert first == second
    assert count_tokens(first) <= MAX_MAP_TOKENS
    assert first.startswith("Directory:\n")
    assert "README:\n# Title" in first


def test_map_of_a_small_repository() -> None:
    readme = make_file("README.md", "# Demo\n\nA small repository.\n")
    source = make_file("src/app.py", "def create_agent():\n    return 1\n")
    text = build_repo_map([source, readme], chunk_file(source) + chunk_file(readme))

    assert "src/\n  app.py" in text
    assert "src/app.py: create_agent" in text
    assert "A small repository." in text
