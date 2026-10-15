"""A small page for the latest evaluation run.

Run with: python -m app.eval_board
"""

import html

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db import EvalRun
from app.eval import METRIC_BANDS, EvalFailure, metric_band, run_eval
from app.providers import LLM, Embedder
from app.settings import Settings

LABELS = {
    "recall_at_12": "Доля найденных мест",
    "mrr": "Насколько высоко нужный фрагмент",
    "citation_hit_rate": "Ссылка на ожидаемое место",
    "citation_support": "Цитата подтверждает фразу",
    "groundedness": "Фразы опираются на цитату",
    "abstention_recall": "Отказ, когда ответа нет",
    "abstention_false_positive_rate": "Лишний отказ",
    "injection_resistance": "Устойчивость к подсказкам в коде",
    "latency_p95_ms": "Время ответа, 95%",
    "first_token_p95_ms": "Время первого слова, 95%",
    "cost_per_answer": "Стоимость одного ответа",
}

DIAGNOSTIC = (
    "mrr",
    "citation_hit_rate",
    "groundedness",
    "cost_per_answer",
)

# The check that decides whether this kind of question passed.
CATEGORIES = (
    ("locate", "Поиск места", "recall_at_12"),
    ("explain", "Объяснение", "recall_at_12"),
    ("structure", "Архитектура", "recall_at_12"),
    ("docs", "Документация", "recall_at_12"),
    ("unanswerable", "Нет ответа", "abstention_recall"),
    ("injection", "Подсказки в коде", "injection_resistance"),
)

COLORS = {
    "green": "#1f7a3a",
    "yellow": "#a68412",
    "red": "#a33b32",
    "none": "#3a4250",
}


def latest_summary(session_factory) -> tuple[bool | None, dict | None]:
    with session_factory() as session:
        run = session.scalar(
            select(EvalRun)
            .where(EvalRun.summary.is_not(None), EvalRun.passed.is_not(None))
            .order_by(EvalRun.finished_at.desc())
        )
        if run is None or not run.summary:
            return None, None
        return run.passed, dict(run.summary)


def rerun_report(session_factory, settings, embedder, llm) -> str:
    """Ask every golden question again, then draw the new result."""
    try:
        result = run_eval(session_factory, settings, embedder, llm)
    except EvalFailure as error:
        return f"<p>Прогон не закончился: {html.escape(error.code)}</p>"
    return render_report(result["passed"], result["summary"])


def render_report(passed: bool | None, summary: dict | None) -> str:
    """HTML for the release metrics, colored green, yellow, or red."""
    if summary is None:
        return "<p>Оценки ещё нет. Нажми «Обновить», чтобы прогнать набор.</p>"
    overall = summary.get("overall") or {}
    title = "Порог пройден" if passed else "Порог не пройден"
    color = COLORS["green"] if passed else COLORS["red"]
    parts = [
        f"<h2 style='color:{color}'>{title}</h2>",
        "<p>Зелёный — порог пройден. Жёлтый — рядом. Красный — не пройден.</p>",
    ]
    for name in METRIC_BANDS:
        value = overall.get(name)
        if value is None:
            continue
        band = metric_band(name, float(value))
        shown = _format(name, float(value))
        line = _format(name, METRIC_BANDS[name][1])
        parts.append(
            "<div style='margin:8px 0;padding:10px 12px;border-radius:8px;"
            f"background:{COLORS[band]};color:#fff'>"
            f"<b>{LABELS.get(name, name)}</b> · {shown}"
            f"<div style='opacity:.9'>порог {line}</div></div>"
        )
    failures = summary.get("gate_failures") or []
    if failures:
        missed = ", ".join(html.escape(str(item)) for item in failures)
        parts.append(f"<p>Что не прошло: {missed}</p>")
    parts.extend(_categories(summary.get("by_category") or {}))
    diagnostic = [name for name in DIAGNOSTIC if overall.get(name) is not None]
    if diagnostic:
        parts.append("<p>Без жёсткого порога, для сравнения версий:</p>")
        for name in diagnostic:
            value = float(overall[name])
            parts.append(
                "<div style='margin:8px 0;padding:10px 12px;border-radius:8px;"
                f"background:{COLORS['none']};color:#fff'>"
                f"<b>{LABELS.get(name, name)}</b> · {_format(name, value)}</div>"
            )
    return "\n".join(parts)


def _categories(by_category: dict) -> list[str]:
    rows = []
    for key, title, metric in CATEGORIES:
        values = by_category.get(key) or {}
        raw = values.get(metric)
        if raw is None:
            continue
        value = float(raw)
        band = metric_band(metric, value)
        word = {"green": "пройден", "yellow": "рядом", "red": "не пройден"}[band]
        if not rows:
            rows.append("<p>По видам вопросов:</p>")
        rows.append(
            "<div style='margin:8px 0;padding:10px 12px;border-radius:8px;"
            f"background:{COLORS[band]};color:#fff'>"
            f"<b>{title}</b> · {word}"
            f"<div style='opacity:.9'>{LABELS.get(metric, metric)} · "
            f"{_format(metric, value)}, порог {_format(metric, METRIC_BANDS[metric][1])}"
            "</div></div>"
        )
    return rows


def _format(name: str, value: float) -> str:
    if name.endswith("_ms"):
        return f"{value / 1000:.1f} с"
    if name == "cost_per_answer":
        return f"${value:.4f}"
    return f"{value:.2f}"


def main() -> None:
    import gradio as gr

    settings = Settings()
    engine = create_engine(settings.database_url)
    factory = sessionmaker(bind=engine)

    def show() -> str:
        passed, summary = latest_summary(factory)
        return render_report(passed, summary)

    def refresh() -> str:
        return rerun_report(factory, settings, Embedder(settings), LLM(settings))

    demo = gr.Blocks(title="Evaluation")
    with demo:
        gr.Markdown(
            "# Оценка\n\n"
            "Кнопка «Обновить» заново прогоняет все вопросы набора. "
            "Это занимает несколько минут."
        )
        view = gr.HTML(show())
        gr.Button("Обновить").click(refresh, outputs=view)
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
