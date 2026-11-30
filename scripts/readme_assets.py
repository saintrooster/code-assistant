"""Rebuild the images in docs/screenshots used by the README.

    python scripts/readme_assets.py chart
    python scripts/readme_assets.py screens --url http://localhost:8502 --user <uuid>
    python scripts/readme_assets.py demo --url http://localhost:8502 --user <uuid>

``chart`` draws docs/evaluation-runs/retrieval-comparison.json (written by
``python -m app.retrieval_bench``) as a light and a dark PNG. ``screens``
opens a running local site and captures the chat answer, its retrieval trace
and the Evaluation tab. ``demo`` asks one real question in an empty chat
and saves the recording as docs/screenshots/demo.gif (needs ffmpeg). Both
sign the session token with this machine's SESSION_SECRET, so they only work
against your own local instance.

Needs Playwright with Chromium (dev only, not in requirements.txt):
    pip install playwright && python -m playwright install chromium
"""

import argparse
import contextlib
import html
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
RESULT = ROOT / "docs" / "evaluation-runs" / "retrieval-comparison.json"

# Categorical slots from a CVD-validated palette (light / dark steps).
SLOTS = {
    "blue": ("#257de0", "#338ced"),
    "orange": ("#f47230", "#e76624"),
    "aqua": ("#00b894", "#00a888"),
    "yellow": ("#f2a600", "#d28e05"),
    "magenta": ("#ee7fac", "#e24d8b"),
}
NEUTRAL = ("#9a9a9a", "#6f6f6f")

KS = (1, 3, 5, 10, 12, 20)


def chart_html(result: dict, dark: bool) -> str:
    strategies = result["strategies"]
    mode = 1 if dark else 0
    lines = [
        ("fts", "Full-text, every word", SLOTS["yellow"][mode]),
        ("vector", "Vector", SLOTS["orange"][mode]),
        ("hybrid", "Hybrid, before", SLOTS["aqua"][mode]),
        ("hybrid-or", "Hybrid, now", SLOTS["blue"][mode]),
        ("hybrid-or+minilm", "Hybrid, now + MiniLM", SLOTS["magenta"][mode]),
    ]
    lines = [line for line in lines if line[0] in strategies]
    surface, ink, ink2, grid, axis = (
        ("#191919", "#efefef", "#9c9c9c", "#303030", "#474747")
        if dark
        else ("#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2")
    )

    # Panel A: recall@k curves.
    width, height = 620, 360
    left, right, top, bottom = 52, 190, 16, 40
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(k: float) -> float:
        return left + (k - 1) / 19 * plot_w

    def y(value: float) -> float:
        return top + (1 - value) * plot_h

    svg = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" '
            'aria-label="Recall at k by retrieval strategy">'
        )
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        svg.append(
            f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="{axis if tick == 0 else grid}" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" '
            f'class="tick">{int(tick * 100)}%</text>'
        )
    for k in KS:
        svg.append(
            f'<text x="{x(k):.1f}" y="{top + plot_h + 18}" text-anchor="middle" '
            f'class="tick">{k}</text>'
        )
    svg.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 4}" text-anchor="middle" '
        'class="axis-title">k (chunks considered)</text>'
    )
    # Direct labels at the right end, nudged apart so they never collide.
    ends = []
    for name, label, color in lines:
        overall = strategies[name]["overall"]
        points = [(x(k), y(overall[f"recall@{k}"])) for k in KS]
        path = " ".join(
            f"{'M' if index == 0 else 'L'}{px:.1f},{py:.1f}"
            for index, (px, py) in enumerate(points)
        )
        svg.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for px, py in points:
            svg.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}" '
                f'stroke="{surface}" stroke-width="2"/>'
            )
        ends.append([points[-1][1], label, overall["recall@20"], color])
    ends.sort(key=lambda item: item[0])
    for index in range(1, len(ends)):
        if ends[index][0] - ends[index - 1][0] < 30:
            ends[index][0] = ends[index - 1][0] + 30
    for label_y, label, value, color in ends:
        lx = left + plot_w + 12
        svg.append(
            f'<rect x="{lx}" y="{label_y - 5:.1f}" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 16}" y="{label_y + 4:.1f}" class="label">{html.escape(label)}</text>'
            f'<text x="{lx + 16}" y="{label_y + 18:.1f}" class="sub">R@20 {value * 100:.0f}%</text>'
        )
    svg.append("</svg>")

    # Panel B: Hit@12 of the spans the answer path actually sends.
    bars = []
    for name, label in (
        ("pipeline-all", "FTS every word (before)"),
        ("pipeline-all+minilm", "  + MiniLM rerank"),
        ("pipeline-any", "FTS any word (now)"),
        ("pipeline-any+minilm", "  + MiniLM rerank"),
    ):
        if name not in strategies:
            continue
        color = SLOTS["blue"][mode] if name == "pipeline-any" else NEUTRAL[mode]
        bars.append((label, strategies[name]["overall"]["recall@12"], color))
    bar_rows = "".join(
        f'<div class="bar-row"><div class="bar-label">{html.escape(label)}</div>'
        f'<div class="bar-track"><div class="bar" style="width:{value * 100:.1f}%;'
        f'background:{color}"></div></div><div class="bar-value">{value * 100:.1f}%</div></div>'
        for label, value, color in bars
    )

    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
    body {{ margin:0; background:{surface}; color:{ink};
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }}
    .card {{ padding:28px 32px 24px; width:1120px; }}
    h1 {{ font-size:22px; margin:0 0 4px; font-weight:650; }}
    .lede {{ color:{ink2}; font-size:14px; margin:0 0 20px; }}
    .panels {{ display:flex; gap:40px; align-items:flex-start; }}
    h2 {{ font-size:14px; font-weight:600; margin:0 0 10px; }}
    .tick {{ fill:{ink2}; font-size:12px; font-variant-numeric:tabular-nums; }}
    .axis-title {{ fill:{ink2}; font-size:12px; }}
    .label {{ fill:{ink}; font-size:13px; font-weight:600; }}
    .sub {{ fill:{ink2}; font-size:12px; }}
    .bars {{ width:420px; }}
    .bar-row {{ display:grid; grid-template-columns:180px 1fr 52px; gap:10px;
      align-items:center; margin:0 0 12px; font-size:13px; }}
    .bar-label {{ color:{ink}; white-space:pre; overflow:hidden; text-overflow:ellipsis; }}
    .bar-track {{ height:18px; background:{grid}; border-radius:4px; overflow:hidden; }}
    .bar {{ height:100%; border-radius:0 4px 4px 0; }}
    .bar-value {{ text-align:right; font-variant-numeric:tabular-nums; color:{ink}; }}
    .note {{ color:{ink2}; font-size:12px; margin-top:14px; line-height:1.45; }}
    </style></head><body><div class="card">
    <h1>Retrieval on {result["questions"]} answerable Sherlock questions</h1>
    <p class="lede">Recall@k = a labelled line range is among the top k chunks.
    {result["chunks"]} indexed chunks, {result["expected_ranges"]} labelled ranges,
    golden set v{result["golden_version"]}.</p>
    <div class="panels">
      <div><h2>Recall@k, ranking only</h2>{"".join(svg)}</div>
      <div class="bars"><h2>Hit@12 of spans sent to the model (full answer path)</h2>
        {bar_rows}
        <div class="note">The answer path adds README context and per-file limits,
        then packs at most {result["config"]["retrieval_max_spans"]} spans.
        Rerankers rescore the first {result["config"]["rerank_top_n"]} fused candidates on CPU.</div>
      </div>
    </div></div></body></html>"""


def render_chart(result_path: Path = RESULT) -> list[Path]:
    from playwright.sync_api import sync_playwright

    result = json.loads(result_path.read_text(encoding="utf-8"))
    written = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for dark in (False, True):
            page = browser.new_page(
                viewport={"width": 1184, "height": 600}, device_scale_factor=2
            )
            page.set_content(chart_html(result, dark))
            target = SHOTS / f"retrieval-comparison{'-dark' if dark else ''}.png"
            page.locator(".card").screenshot(path=str(target))
            written.append(target)
            page.close()
        browser.close()
    return written


def _settle(page, seconds: float = 4) -> None:
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    time.sleep(1)
    # The "running" widget may never appear on a fast rerun.
    with contextlib.suppress(PlaywrightTimeout):
        page.wait_for_selector(
            "[data-testid=stStatusWidget]", state="detached", timeout=30_000
        )
    time.sleep(seconds)


def capture_screens(
    url: str, user: str, chat_index: int, eval_index: int
) -> list[Path]:
    from playwright.sync_api import sync_playwright

    sys.path.insert(0, str(ROOT))
    from app.settings import Settings
    from app.site import sign_user

    token = sign_user(Settings(), user)
    written = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(
            viewport={"width": 1440, "height": 900}, device_scale_factor=2
        )

        def open_repo(index: int) -> None:
            page.goto(f"{url}/?session={token}")
            page.wait_for_selector("[data-testid=stApp]", timeout=60_000)
            _settle(page)
            page.get_by_role("button", name="sherlock-project/sherlock").nth(
                index
            ).click()
            _settle(page)

        def shot(name: str, height: int = 900) -> None:
            target = SHOTS / name
            page.screenshot(
                path=str(target), clip={"x": 0, "y": 0, "width": 1440, "height": height}
            )
            written.append(target)

        open_repo(chat_index)
        shot("sherlock-answer.png", 760)
        page.get_by_role("button", name="Show trace").first.click()
        _settle(page, 2)
        # Data frames paint onto a canvas after the page settles.
        page.wait_for_selector("[data-testid=stDataFrame] canvas", timeout=30_000)
        page.locator("[data-testid=stDataFrame]").first.scroll_into_view_if_needed()
        page.mouse.wheel(0, -10_000)
        time.sleep(4)
        shot("sherlock-trace.png", 900)

        open_repo(eval_index)
        page.get_by_role("button", name="Evaluation").click()
        _settle(page, 6)
        shot("sherlock-evaluation.png", 900)
        browser.close()
    return written


DITHER = "paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
DEMO_QUESTION = "Where is handling of several usernames in one run implemented?"


def record_demo(url: str, user: str, chat_index: int) -> list[Path]:
    """Ask one real question in an empty chat, open its trace, save a GIF.

    Asks the configured model once. Needs ffmpeg on PATH.
    """
    import shutil
    import subprocess
    import tempfile

    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    sys.path.insert(0, str(ROOT))
    from app.settings import Settings
    from app.site import sign_user

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is not on PATH")
    token = sign_user(Settings(), user)
    size = {"width": 1280, "height": 800}
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            viewport=size, record_video_dir=folder, record_video_size=size
        )
        page = context.new_page()
        began = time.monotonic()
        page.goto(f"{url}/?session={token}")
        page.wait_for_selector("[data-testid=stApp]", timeout=60_000)
        _settle(page, 3)
        page.get_by_role("button", name="sherlock-project/sherlock").nth(
            chat_index
        ).click()
        _settle(page, 3)
        traces = page.get_by_role("button", name="Show trace").count()
        box = page.get_by_placeholder("Ask a question about this repository")
        box.scroll_into_view_if_needed()
        start = time.monotonic() - began - 0.5
        box.click()
        box.type(DEMO_QUESTION, delay=45)
        time.sleep(0.6)
        page.get_by_role("button", name="Send").click()
        page.wait_for_function(
            "[...document.querySelectorAll('button')]"
            f".filter(b => b.innerText.trim() === 'Show trace').length > {traces}",
            timeout=120_000,
        )
        _settle(page, 4)
        page.get_by_role("button", name="Show trace").last.click()
        _settle(page, 1)
        with contextlib.suppress(PlaywrightTimeout):
            page.wait_for_selector("[data-testid=stDataFrame] canvas", timeout=30_000)
        time.sleep(2.5)
        page.mouse.wheel(0, 500)
        time.sleep(3)
        end = time.monotonic() - began
        video = page.video.path()
        context.close()
        browser.close()

        target = SHOTS / "demo.gif"
        frames = "fps=10,scale=960:-1:flags=lanczos"
        clip = ["-ss", f"{start:.1f}", "-to", f"{end:.1f}", "-i", str(video)]
        palette = Path(folder) / "palette.png"
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", *clip, "-vf",
             f"{frames},palettegen=max_colors=128:stats_mode=diff", str(palette)],
            check=True,
        )  # fmt: skip
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", *clip, "-i", str(palette),
             "-lavfi", f"{frames}[x];[x][1:v]{DITHER}", str(target)],
            check=True,
        )  # fmt: skip
    return [target]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/readme_assets.py")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("chart")
    screens = sub.add_parser("screens")
    screens.add_argument("--url", default="http://localhost:8502")
    screens.add_argument("--user", required=True, help="user id that owns the chats")
    screens.add_argument("--chat-index", type=int, default=0)
    screens.add_argument("--eval-index", type=int, default=1)
    demo = sub.add_parser("demo")
    demo.add_argument("--url", default="http://localhost:8502")
    demo.add_argument("--user", required=True, help="user id that owns the chats")
    demo.add_argument("--chat-index", type=int, default=1, help="an empty chat")
    args = parser.parse_args(argv)
    SHOTS.mkdir(parents=True, exist_ok=True)
    if args.command == "chart":
        paths = render_chart()
    elif args.command == "demo":
        paths = record_demo(args.url, args.user, args.chat_index)
    else:
        paths = capture_screens(args.url, args.user, args.chat_index, args.eval_index)
    for path in paths:
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
