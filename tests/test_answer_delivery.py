from contextlib import nullcontext
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import SecretStr

from app import site
from app.ask import INSUFFICIENT_MESSAGE
from app.db import Query
from app.providers import LLM, FakeEmbedder, FakeLLM
from app.settings import Settings
from app.web import _conversation
from tests.test_answer import _ready


@pytest.mark.parametrize(
    "reply,status,expected",
    [
        (
            "Alpha returns 1 [S1:1-2].",
            "answered",
            "https://github.com/acme/app/blob/abc123/pkg/app.py#L1-L2",
        ),
        ("Alpha pays cash [S99].", "insufficient", INSUFFICIENT_MESSAGE),
        ("INSUFFICIENT_EVIDENCE\nMaybe cash.", "insufficient", INSUFFICIENT_MESSAGE),
        (None, "failed", "The request failed (stream_interrupted)."),
    ],
)
def test_live_chat_reopened_history_and_details(
    db, monkeypatch, reply, status, expected
):
    source, _ = _ready(db, github=True)
    settings = Settings(_env_file=None, llm_api_key=SecretStr("stub"))
    if reply is None:
        # A clean HTTP EOF after two tokens, including a superficially valid citation.
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"Alpha pays cash"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":" [S1]."}}]}\n\n',
            )
        )
        model = LLM(settings, transport=transport)
    else:
        model = FakeLLM(reply)
    monkeypatch.setattr(site, "LLM", lambda _: model)
    monkeypatch.setattr(site, "Embedder", lambda _: FakeEmbedder())
    monkeypatch.setattr(site, "_session", lambda _: nullcontext(db))
    screen = MagicMock()
    screen.columns.return_value = [nullcontext(), nullcontext()]
    screen.session_state = {"source_id": str(source.id)}
    screen.button.return_value = False
    monkeypatch.setattr(site, "st", screen)
    monkeypatch.setattr(site, "_user_message", MagicMock())
    site._ask(settings, source.owner_id, source.id, "What does alpha do?")
    box = screen.empty.return_value
    assert box.text.call_count
    for attempt in box.text.call_args_list:
        draft = attempt.args[0]
        assert draft.startswith("Generating answer")
        assert "INSUFFICIENT_EVIDENCE" not in draft
    terminal = (box.error if status == "failed" else box.markdown).call_args.args[0]
    assert expected in terminal
    db.expire_all()
    query = db.query(Query).one()
    assert query.status == status
    if status == "failed":
        assert query.answer is None
        assert query.error_code == "stream_interrupted"

    monkeypatch.setattr(site, "_sidebar", MagicMock())
    monkeypatch.setattr(site, "_repo_header", MagicMock())
    chat = MagicMock()
    monkeypatch.setattr(site, "_chat_page", chat)
    site._workspace(settings, source.owner_id)
    turns = chat.call_args.args[3]
    assert turns[0][2] == terminal
    screen.markdown.reset_mock()
    site._trace_page(settings, source.owner_id, str(query.id))
    assert screen.markdown.call_args.args[0] == terminal
    html = _conversation(db, source.owner_id, source)[0].html
    if status == "answered":
        assert expected in html
    else:
        assert "cash" not in terminal and "cash" not in html
        assert "INSUFFICIENT_EVIDENCE" not in html
