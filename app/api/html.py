"""Render an answer to HTML. Raw HTML, images, and non-GitHub links do not survive."""

from urllib.parse import urlparse

import nh3
from markdown_it import MarkdownIt

_MARKDOWN = MarkdownIt("commonmark", {"html": False, "linkify": False})
_MARKDOWN.disable(["image"])

_TAGS = {
    "p",
    "br",
    "ul",
    "ol",
    "li",
    "code",
    "pre",
    "strong",
    "em",
    "a",
    "blockquote",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "hr",
}


def render_answer(markdown: str) -> str:
    """Markdown with HTML disabled, then a sanitizer. Images are dropped."""
    rendered = _MARKDOWN.render(markdown or "")
    clean = nh3.clean(
        rendered,
        tags=_TAGS,
        attributes={"a": {"href"}},
        url_schemes={"https"},
        link_rel="noopener noreferrer",
    )
    return _github_links_only(clean)


def _github_links_only(html: str) -> str:
    pieces: list[str] = []
    cursor = 0
    lower = html.lower()
    while True:
        start = lower.find("<a ", cursor)
        if start < 0:
            pieces.append(html[cursor:])
            break
        open_end = lower.find(">", start)
        close = lower.find("</a>", open_end)
        if open_end < 0 or close < 0:
            pieces.append(html[cursor:])
            break
        pieces.append(html[cursor:start])
        tag = html[start : open_end + 1]
        body = html[open_end + 1 : close]
        href = _href(tag)
        if href and _is_github(href):
            pieces.append(html[start : close + 4])
        else:
            pieces.append(body)
        cursor = close + 4
    return "".join(pieces)


def _href(tag: str) -> str | None:
    marker = 'href="'
    start = tag.lower().find(marker)
    if start < 0:
        return None
    value_at = start + len(marker)
    end = tag.find('"', value_at)
    if end < 0:
        return None
    return tag[value_at:end]


def _is_github(href: str) -> bool:
    parsed = urlparse(href)
    return parsed.scheme == "https" and parsed.hostname == "github.com"
