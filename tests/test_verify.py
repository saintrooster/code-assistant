"""The claim check that removes claims their cited lines do not support."""

import uuid

from app.ask import (
    INSUFFICIENT_MESSAGE,
    FinalEvent,
    SentSpan,
    answer_question,
    validate,
    verify_answer,
)
from app.db import Citation, Query
from app.providers import FakeEmbedder, LLMError
from app.settings import Settings
from app.verify import (
    Evidence,
    check_claims,
    claim_groups,
    parse_supported,
    parse_verdict,
)
from tests.test_agent import ScriptedLLM, _repo

CHUNK = uuid.UUID("00000000-0000-0000-0000-000000000001")
SENT = {
    "S1": SentSpan(chunk_id=CHUNK, start_line=10, end_line=13, path="cli.py"),
}
EVIDENCE = {
    CHUNK: Evidence(
        path="cli.py",
        start_line=10,
        text="parser.add_argument('--csv')\n# writes a CSV file\nx = 1\ny = 2",
    )
}
ANSWER = (
    "Use `--csv` to write a CSV file. [S1:10-11]\n\n"
    "For example, run `sherlock --csv user123`. [S1:10-10]"
)


def _settings(**values) -> Settings:
    return Settings(_env_file=None, **values)


def test_groups_follow_markers_and_adjacent_markers_share_a_claim() -> None:
    text = "One. [S1] [S2] Two. [S3]"
    offsets = {5: 1, 10: 2, 20: 3}
    groups = claim_groups(text, offsets)
    assert [g.text for g in groups] == ["One.", "Two."]
    assert [g.ordinals for g in groups] == [[1, 2], [3]]
    assert text[groups[1].start : groups[1].end] == " Two. [S3]"


def test_parse_supported() -> None:
    assert parse_supported('ok {"supported": [1, 3, 9, true, "2"]}', 3) == {1, 3}
    assert parse_supported("all good", 3) is None


def test_parse_revisions_ignore_markers_and_supported_claims() -> None:
    verdict = parse_verdict(
        '{"supported": [1], "revised": {"1": "x", "2": "short", "3": "a [S1]"}}', 3
    )
    assert verdict.supported == {1}
    assert verdict.revised == {2: "short"}


def test_revision_that_passes_replaces_the_claim_and_keeps_markers() -> None:
    validated = validate(ANSWER, SENT)
    llm = ScriptedLLM(
        '{"supported": [1], "revised": {"2": "The option is `--csv`."}}',
        '{"supported": [1]}',
    )
    checked, _ = verify_answer(llm, validated, SENT, EVIDENCE, _settings())

    assert checked.answer == (
        "Use `--csv` to write a CSV file. [S1:10-11]\n\n"
        "The option is `--csv`. [S1:10-10]"
    )
    assert len(checked.citations) == 2
    # The second check sees only the revision, with the same cited lines.
    assert "<<<CLAIM 1>>>\nThe option is `--csv`." in llm.prompts[1]
    assert "<<<CLAIM 2>>>" not in llm.prompts[1]


def test_revision_that_fails_the_second_check_is_removed() -> None:
    validated = validate(ANSWER, SENT)
    llm = ScriptedLLM(
        '{"supported": [1], "revised": {"2": "Run `sherlock --csv`."}}',
        '{"supported": []}',
    )
    checked, _ = verify_answer(llm, validated, SENT, EVIDENCE, _settings())
    assert checked.answer == "Use `--csv` to write a CSV file. [S1:10-11]"


def test_unsupported_claim_and_its_marker_are_removed() -> None:
    validated = validate(ANSWER, SENT)
    llm = ScriptedLLM('{"supported": [1]}')
    checked, usage = verify_answer(llm, validated, SENT, EVIDENCE, _settings())

    assert checked.status == "answered"
    assert checked.answer == "Use `--csv` to write a CSV file. [S1:10-11]"
    assert [c.start_line for c in checked.citations] == [10]
    assert usage is not None
    prompt = llm.prompts[0]
    assert "<<<CLAIM 2>>>\nFor example, run `sherlock --csv user123`." in prompt
    assert "cli.py:10-11\nparser.add_argument('--csv')\n# writes a CSV file" in prompt


def test_nothing_supported_becomes_insufficient() -> None:
    validated = validate(ANSWER, SENT)
    checked, _ = verify_answer(
        ScriptedLLM('{"supported": []}'), validated, SENT, EVIDENCE, _settings()
    )
    assert checked.status == "insufficient"
    assert checked.insufficient_reason == "model"
    assert checked.answer == INSUFFICIENT_MESSAGE


def test_checker_failure_keeps_the_answer() -> None:
    validated = validate(ANSWER, SENT)
    for reply in ("I cannot tell.", LLMError("unavailable", "down", retryable=True)):
        checked, _ = verify_answer(
            ScriptedLLM(reply), validated, SENT, EVIDENCE, _settings()
        )
        assert checked == validated


def test_claim_without_evidence_is_not_sent_to_the_checker() -> None:
    validated = validate(ANSWER, SENT)
    result = check_claims(ScriptedLLM(), validated.answer, validated.citations, {})
    assert result.checked is False and result.answer == validated.answer


def test_classic_pipeline_stores_only_checked_claims(db) -> None:
    source, alpha, _billing = _repo(db)
    llm = ScriptedLLM(
        "alpha calls charge_invoice. [S1:1-2] It retries three times. [S1:2-2]",
        '{"supported": [1]}',
    )
    settings = Settings(
        _env_file=None,
        github_token=None,
        embedding_api_key=None,
        retrieval_top_k=1,
        retrieval_max_spans=1,
    )
    events = list(
        answer_question(
            db,
            source,
            "What does alpha do?",
            settings=settings,
            embedder=FakeEmbedder(),
            llm=llm,
        )
    )
    final = events[-1]
    assert isinstance(final, FinalEvent)
    assert final.answer == "alpha calls charge_invoice. [S1:1-2]"
    query = db.get(Query, final.query_id)
    assert query.answer == final.answer
    assert query.input_tokens > 0
    stored = db.query(Citation).filter(Citation.query_id == final.query_id).all()
    assert [(c.chunk_id, c.start_line, c.end_line) for c in stored] == [
        (alpha.id, 1, 2)
    ]


def test_text_after_the_last_citation_is_removed() -> None:
    answer = (
        ANSWER
        + "\n\nAliases are stored in `/etc/llm/aliases.conf`. INSUFFICIENT_EVIDENCE"
    )
    validated = validate(answer, SENT)
    llm = ScriptedLLM('{"supported": [1, 2]}')
    checked, _ = verify_answer(llm, validated, SENT, EVIDENCE, _settings())
    assert checked.answer == ANSWER
    assert "aliases.conf" not in llm.prompts[0]


def test_punctuation_after_the_last_citation_stays() -> None:
    answer = ANSWER + "."
    validated = validate(answer, SENT)
    checked, _ = verify_answer(
        ScriptedLLM('{"supported": [1, 2]}'), validated, SENT, EVIDENCE, _settings()
    )
    assert checked.answer == answer


def test_failed_check_keeps_the_text_after_the_last_citation() -> None:
    answer = ANSWER + "\n\nSee the docs for more."
    validated = validate(answer, SENT)
    checked, _ = verify_answer(
        ScriptedLLM("I cannot tell."), validated, SENT, EVIDENCE, _settings()
    )
    assert checked == validated
