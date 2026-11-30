"""The agent's tools and the policy that decides whether a call may run.

Every tool is read-only and bound to one repository when the graph is built,
so no argument can reach another repository, the file system or the network.
The policy checks each call the model asks for before it runs:

- the tool is known and listed in ``AGENT_TOOLS`` (the allowlist);
- the arguments match the tool's schema, with length limits;
- a path is relative, stays inside the repository and is an indexed file;
- a line range is no longer than ``AGENT_READ_MAX_LINES``;
- the same call is not repeated;
- the question still has calls left (``AGENT_MAX_TOOL_CALLS``).

A denied call does not run. The reason is shown to the model and stored in the
trace, and the attempt counts against the budget, so denials cannot loop.
"""

import json
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class SearchCodeArgs(_Args):
    query: str = Field(min_length=1, max_length=300)


class FindSymbolArgs(_Args):
    name: str = Field(min_length=1, max_length=200, pattern=r"^[\w.$:<>-]+$")


class ReadLinesArgs(_Args):
    path: str = Field(min_length=1, max_length=500)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> "ReadLinesArgs":
        if self.end_line < self.start_line:
            raise ValueError("end_line is before start_line")
        return self


TOOL_ARGS: dict[str, type[_Args]] = {
    "search_code": SearchCodeArgs,
    "find_symbol": FindSymbolArgs,
    "read_lines": ReadLinesArgs,
}

TOOL_DESCRIPTIONS = {
    "search_code": (
        'search_code({"query": str}): hybrid semantic and text search over code '
        "and documentation"
    ),
    "find_symbol": (
        'find_symbol({"name": str}): definitions of a function, class or method '
        "with exactly this name"
    ),
    "read_lines": (
        'read_lines({"path": str, "start_line": int, "end_line": int}): the indexed '
        "snippets that cover these lines of one file"
    ),
}


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    def key(self) -> str:
        return self.tool + json.dumps(self.args, sort_keys=True, ensure_ascii=False)

    def text(self) -> str:
        return f"{self.tool}({json.dumps(self.args, ensure_ascii=False)})"


@dataclass(frozen=True)
class ToolPolicy:
    allowed: tuple[str, ...]
    max_calls: int
    read_max_lines: int
    paths: frozenset[str]

    def describe(self) -> list[str]:
        return [TOOL_DESCRIPTIONS[name] for name in self.allowed if name in TOOL_ARGS]

    def check(
        self, call: ToolCall, attempted: list[ToolCall]
    ) -> tuple[_Args | None, str | None]:
        """The validated arguments, or None and the reason the call is denied."""
        if len(attempted) >= self.max_calls:
            return None, "budget_exhausted"
        if call.tool not in TOOL_ARGS:
            return None, "unknown_tool"
        if call.tool not in self.allowed:
            return None, "tool_not_allowed"
        try:
            args = TOOL_ARGS[call.tool].model_validate(call.args)
        except ValidationError:
            return None, "invalid_arguments"
        if any(earlier.key() == call.key() for earlier in attempted):
            return None, "duplicate_call"
        if isinstance(args, ReadLinesArgs):
            path = PurePosixPath(args.path)
            if (
                "\\" in args.path
                or path.is_absolute()
                or ".." in path.parts
                or ":" in args.path
            ):
                return None, "path_outside_repository"
            if args.path not in self.paths:
                return None, "path_not_indexed"
            if args.end_line - args.start_line + 1 > self.read_max_lines:
                return None, "range_too_large"
        return args, None
