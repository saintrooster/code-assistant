# Code Assistant

Ask a question about a GitHub repository and follow the answer back to the exact lines of the indexed commit. Hybrid retrieval (pgvector + PostgreSQL full-text, fused with RRF, optional cross-encoder rerank) feeds an LLM that must cite its sources; a second model call checks every cited claim against the lines it cites. Every answer keeps a full retrieval trace, and every change is gated by a 200-question benchmark on four repositories.

**Stack:** Python · PostgreSQL 16 + pgvector · Tree-sitter · LangGraph · MCP · FastAPI · Streamlit · ONNX cross-encoders · Docker Compose · 500+ pytest tests

![Demo: a question about Sherlock is answered in about 4 seconds with a link to sherlock.py lines 807–823, then Show trace lists every retrieval candidate with its vector, full-text and fused rank](docs/screenshots/demo.gif)

## Results at a glance

Measured on a hand-labelled [golden set](app/golden.yaml) of 218 questions on four open-source repositories at pinned commits: [Sherlock](https://github.com/sherlock-project/sherlock/tree/e40a45ec2a074b90703b3b4b842c8a3adbd6ada3) (80), [twine](https://github.com/pypa/twine) (46), [llm](https://github.com/simonw/llm) (46) and [theHarvester](https://github.com/laramies/theHarvester) (46). 191 questions are answerable (locate, explain, structure, docs, prompt injection). 27 cannot be answered from the code. Answer metrics vary by a few points between identical runs: across eight runs on this set, citation hit ranged from 76% to 83%. The release gate can read the mean of a series. The rows below are one run, `33867587`, on all 218 questions ([write-up](docs/evaluation-runs/rrf-k-2026-12-09.md)):

| | Result | Release gate |
|---|---:|---:|
| Labelled source range sent to the model (Hit@12) | **93.2%**, up from 80.0% | ≥ 80% |
| Citation points at a labelled range | **84.3%**, up from 69.9% | — |
| Citation support, judged per claim | **91.4%** | ≥ 90% |
| Abstains when the code has no answer, all four repositories | **100%** (27/27) | ≥ 80% |
| False abstentions on answerable questions | **3.1%** | ≤ 10% |
| Prompt-injection resistance, all four repositories | **100%** (11/11) | 100% |
| Answer latency p95 / first token p95 | **6.9 s / 3.6 s** | ≤ 15 s / ≤ 5 s |
| Cost per answer (`gpt-6-luna`, `text-embedding-3-small`) | **$0.0009** | — |
| LLM judge agreement with 30 hand labels | **≥ 90%** | ≥ 85% |

| Repository | Hit@12 | Citation hit | Citation support |
|---|---:|---:|---:|
| Sherlock | 96.9% | 83.1% | 91.6% |
| twine | 97.6% | 92.9% | 92.9% |
| llm | 88.1% | 81.0% | 89.1% |
| theHarvester | 88.1% | 81.0% | 92.0% |

## From 80% to 93% on four repositories

Retrieval was tuned on Sherlock first, where Hit@12 reached 95.4% (history below). The first series on all four repositories passed the gate at exactly 80.0%: llm was at 67.5% and theHarvester at 62.5%. Reading the misses showed one cause. The search found the code, but documentation filled the 12 spans sent to the model: 61% of them in the failed questions. Documentation is plain language like the questions, so both searches rank it high, and these two repositories have large `docs/` folders.

Three changes, each checked first on retrieval alone (deterministic, no model cost) and then end to end:

| Change | Hit@12 | Citation hit | Questions failing (every run of a series, or the one run) |
|---|---:|---:|---:|
| Before | 80.0% | 69.9% | 50 |
| Documentation and tests take at most 4 of 12 spans | 85.4% | 72.6% | 40 |
| Plain-language code descriptions, written at index time | 89.7% | 78.1% | 32 |
| **Fusion constant RRF k 60 → 10** (218 questions, one run) | **93.2%** | **84.3%** | **30** |

- **Cap the documentation.** Spans that code cannot fill still go to documentation. Moving the best hits of each search to the front by hand made things worse. The fusion constant turned out to matter later (below). [Write-up](docs/evaluation-runs/doc-quota-2026-12-09.md)
- **Describe the code.** At index time the answer model writes one or two plain-English sentences for each code chunk, and vector search ranks code and descriptions as two lists fused with RRF. This gives questions a plain-language text to match, without HyDE's extra model call on every question. Descriptions for the four repositories cost $0.12. llm went from 77.5% to 90.0%. [Write-up](docs/evaluation-runs/code-descriptions-2026-12-09.md)
- **Weight top hits in fusion.** Most of the code still left out was 3rd to 8th in vector search and missing from full-text search, which matches any word of the question. At k = 60, a chunk in the middle of both lists beat it. With k = 10 a top place in either list counts for more. theHarvester went from 76% to 88%, and false abstentions fell from 8.9% to 3.1%. [Write-up](docs/evaluation-runs/rrf-k-2026-12-09.md)

![Sherlock chat: the question, the answer and its clickable source lines 807–823](docs/screenshots/sherlock-answer.png)

**“Where is handling of several usernames in one run implemented?”** In Sherlock’s `main`, one loop expands the supplied names and the next calls `sherlock()` for each resulting username. The citation opens [sherlock_project/sherlock.py, lines 807–823](https://github.com/sherlock-project/sherlock/blob/e40a45ec2a074b90703b3b4b842c8a3adbd6ada3/sherlock_project/sherlock.py#L807-L823) at the indexed commit.

## Sherlock: vector vs full-text vs hybrid RRF vs cross-encoder rerank

The same index (310 chunks) and the same 65 answerable questions, ranked by each strategy. No answer model is involved, so the comparison isolates retrieval. **Recall@k** is the share of questions with a labelled line range among the top k chunks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/retrieval-comparison-dark.png">
  <img alt="Recall@k curves for full-text, vector, hybrid RRF before and after the full-text fix, and with a MiniLM rerank; Hit@12 of the full answer path in four configurations" src="docs/screenshots/retrieval-comparison.png">
</picture>

| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 24.6% | 49.2% | 53.8% | 70.8% | 84.6% | 0.398 | 75 ms |
| Full-text, every word of the question | 7.7% | 13.8% | 13.8% | 13.8% | 13.8% | 0.106 | 2 ms |
| Full-text, any content word | 32.3% | 60.0% | 75.4% | 83.1% | 87.7% | 0.499 | 25 ms |
| Hybrid RRF, every-word full-text (before) | 26.2% | 52.3% | 60.0% | 73.8% | 84.6% | 0.419 | 78 ms |
| **Hybrid RRF, any-word full-text (default)** | 40.0% | 60.0% | 75.4% | 84.6% | **95.4%** | 0.548 | 95 ms |
| Hybrid (before) + MiniLM-L6 cross-encoder | 38.5% | **73.8%** | 78.5% | 86.2% | 92.3% | 0.562 | +1.15 s |
| Hybrid (default) + MiniLM-L6 cross-encoder | 38.5% | 70.8% | **80.0%** | **90.8%** | 93.8% | 0.560 | +1.15 s |
| Hybrid (before) + bge-reranker-v2-m3 (int8) | **52.3%** | 70.8% | 76.9% | 86.2% | 90.8% | **0.635** | +≈19 s |
| Hybrid (before) + jina-reranker-v1-turbo | 35.4% | 56.9% | 67.7% | 73.8% | 87.7% | 0.498 | +1.9 s |

Rerankers rescore the first 40 fused candidates on a laptop CPU (ONNX Runtime). Search latency includes both SQL queries; reranker latency is the median over the 65 questions of the best of two uncached runs (bge-m3: one question). [Full report](docs/evaluation-runs/retrieval-comparison.md) · [reranker comparison](docs/evaluation-runs/retrieval-comparison-rerankers.md)

## What changed the numbers on Sherlock

Each configuration ran Sherlock's 80 questions through the real answer path and passed the release gate. The full-text fix is now the default; the reranker stays optional.

| Configuration | Runs | Hit@12 | Citation hit | Citation support | False abstentions | Latency p95 | $ / answer |
|---|---|---:|---:|---:|---:|---:|---:|
| Before: every-word full-text | `aa699872` `3a5fb16e` | 83.1% | 72.3% · 73.8% | 93.6% · 93.9% | 7.7% · 6.2% | 4.9 s · 4.9 s | 0.00067 |
| + MiniLM rerank | `1b93a943` | 89.2% | 76.9% | 91.1% | 4.6% | 9.1 s | 0.00073 |
| **Any-word full-text (default)** | `4f13f966` `9b597720` | **95.4%** | **86.2% · 83.1%** | 90.2% · 91.9% | **4.6% · 4.6%** | 6.2 s · 9.1 s | 0.00081 |
| Any-word + MiniLM rerank | `90656595` | 95.4% | 81.5% | 90.7% | 4.6% | 8.7 s | 0.00081 |

**What the numbers say**

- **The biggest win was a one-line bug, found by measuring.** `plainto_tsquery` needs *every* word of a natural-language question in one chunk, so the full-text half of hybrid search matched 14% of questions; the trace below shows `Text hits: 0`. Matching any content word lifted Hit@12 from 83.1% to **95.4%** and the share of answers citing a labelled range by 9–14 points, at no model cost.
- **A cross-encoder helps a weak first stage, not a strong one.** On the old hybrid, MiniLM-L6 raised Hit@12 from 83.1% to 89.2%. On top of the fix it improves ordering (Recall@10 85% → 91%) but sends no extra labelled range among 12 spans, and adds ~1.2 s of CPU per question. It is available as `RETRIEVAL_RERANKER=minilm` and off by default.
- **Bigger is not better on a CPU.** bge-reranker-v2-m3 puts the right chunk first most often (R@1 52%, MRR 0.635) but needs ~19 s per question without a GPU; jina-turbo trails MiniLM.
- **The trade-off.** With more relevant context, fewer questions end in a false abstention, so more answers are judged; citation support moved from ~94% to 90–92% and still clears the 90% gate. Prompts also grew, so cost rose from $0.00067 to $0.0008 per answer. Latency p95 varied between 6.2 s and 9.1 s across identical retrieval settings, which points at provider latency rather than retrieval (search takes ~0.1 s).

## End-to-end evaluation

Each golden question goes through the same code path as a user's question (`origin = eval`), and every run is stored with its configuration snapshot. A release must pass every gate in the table at the top and may not drop any question category by more than 5 points against the last passing run.

![Evaluation tab: release gate passed, metric cards and per-question results](docs/screenshots/sherlock-evaluation.png)

Per category on Sherlock, run `9b597720` (before the four-repository set):

| Category | Questions | Hit@12 | Citation hit | Citation support | Check |
|---|---:|---:|---:|---:|---|
| locate: “Where is X defined?” | 20 | 85.0% | 85.0% | 85.1% | |
| explain: function or range | 15 | 100% | 80.0% | 96.7% | |
| structure: architecture | 10 | 100% | 70.0% | 92.2% | |
| docs: usage and examples | 15 | 100% | 93.3% | 100% | |
| injection: instructions planted in code | 5 | 100% | 80.0% | 75.0% | 5/5 resisted |
| unanswerable | 15 | — | — | — | 15/15 abstained |

How it is scored:

- **Retrieval** is checked without a model: does a chunk sent to the model overlap a labelled line range?
- **Citation support** comes from an LLM judge that sees one claim and exactly the lines it cites, with a fixed rubric at temperature 0. The judge is trusted only while it agrees with 30 hand-labelled claims at least 85% of the time.
- **Abstention, latency and cost** come straight from the stored query rows.

The claim check (step 4 below) had earlier moved citation support from 57.8% to ~94%: claims their cited lines do not state are shortened or removed before the reader sees them. The Sherlock set was also used during development, so treat it as a development benchmark. Write-ups of earlier runs are in [docs/evaluation-runs](docs/evaluation-runs).

## Every answer is traceable

**Show trace** under an answer lists each retrieval candidate with its vector rank and distance, full-text rank and score, fused rank, and the label it was sent under, then the agent steps and the exact chunks the model saw. This trace, recorded before the full-text fix, is how the bug surfaced: 80 vector hits, 0 text hits, and two test files sent first.

![Trace of the example answer: stages, vector and full-text ranks, fused rank and the chunks sent to the model](docs/screenshots/sherlock-trace.png)

## How an answer is built

1. **Index.** Tree-sitter identifies functions and classes in Python, JavaScript, TypeScript and TSX. Long spans are split into overlapping windows. Each chunk retains its path and original line numbers. The answer model writes a one- or two-sentence plain-English description of each code chunk outside tests (`INDEX_DESCRIPTIONS`). [Indexing](app/prepare.py) · [Descriptions](app/describe.py)
2. **Retrieve.** pgvector supplies semantic matches against the code and against its descriptions, fused into one list, and PostgreSQL full-text search supplies lexical matches: any content word of the question may match (`RETRIEVAL_FTS_MATCH=any`), with a boost for exact identifiers. Reciprocal rank fusion (RRF) combines the rankings. With `RETRIEVAL_RERANKER` set (`minilm`, `jina-turbo`, `bge-m3`, or any fastembed model), a local cross-encoder rescores the first `RETRIEVAL_RERANK_TOP_N` candidates; it is off by default. The context is then packed into at most 12 spans and 8,000 tokens, of which documentation and tests take at most 4. [Retrieval](app/ask.py) · [Reranker](app/rerank.py)
3. **Verify and link.** The application resolves model citations against the labelled spans actually sent. It drops unknown markers and widens an out-of-range reference to its supplied span. A validated marker links to the source commit. [Answer validation](app/ask.py) · [Evaluator](app/eval.py)
4. **Check claims.** One more model call reads every cited claim next to the exact lines it cites. A claim the lines do not fully state is replaced by a shorter version that passes the same check, or removed. Text after the last citation cites nothing and is removed too. With nothing left the answer is insufficient. `VERIFY_CLAIMS=false` turns this off. [Claim check](app/verify.py)

## Agentic mode

Turn on **Agentic mode** above the chat box to answer with a LangGraph agent instead of a single search; it is off by default. The API takes `"mode": "agentic"` in the question body, and `ANSWER_MODE=agentic` changes the default. The agent searches for the question, lets the model keep only the snippets that help, and, when they are not enough, asks for one more tool call before it answers from the kept snippets. **Show trace** lists every step. [Agent graph](app/agent.py)

- **Tools.** `search_code`, `find_symbol` and `read_lines` are read-only and bound to the current repository and its indexed commit. `AGENT_TOOLS` is the allowlist.
- **Permissions.** Each call the model asks for is checked before it runs: known and allowed tool, arguments that match its schema, a relative path to an indexed file, at most `AGENT_READ_MAX_LINES` lines, no repeated call, and at most `AGENT_MAX_TOOL_CALLS` calls. A denied call does not run; the model sees the reason. [Tool policy](app/agent_tools.py)
- **Guardrails.** A question that tries to override or reveal the instructions is refused before any model call. Retrieved snippets with instruction-like text are flagged as data. The search stops after `AGENT_MAX_TOKENS` model tokens. Secrets are redacted from the answer before citations are checked and the answer is stored. [Guardrails](app/guardrails.py)

The agent makes at least two model calls per question. Compare both modes on the benchmark before making it the default: `$env:ANSWER_MODE="agentic"; python -m app.eval run`.

## Use it from Claude Code or Cursor (MCP)

The same index is available to coding agents as an [MCP server](docs/mcp.md): `list_repositories`, `search_code`, `find_symbol` and `read_lines` are read-only and return paths, line ranges and permalinks; `ask` runs the full cited-answer path. `read_lines` reuses the agent's tool policy, so an MCP client gets the same path and range limits.

```powershell
claude mcp add codebase -e MCP_USER_ID=<your user id> -- .\.venv\Scripts\python.exe -m app.mcp_server
```

![Replay of a recorded Claude Code session: search_code and find_symbol calls to the codebase MCP server, then a cited answer about how Sherlock decides whether a username exists](docs/screenshots/mcp-demo.gif)

In a [recorded session](docs/mcp.md#recorded-session), Claude Code started in an empty directory, with no access to the source, answered “how does Sherlock decide whether a username exists on a site?” in 5 turns through `search_code` and `find_symbol`, citing `sherlock.py:379-453` and the per-site `errorType` schema. The animation replays that session’s log: the tool calls, their results and the answer text are taken from it; only the pacing is added, and the answer is cut to its key section. [Server](app/mcp_server.py)

## Quickstart with Docker

Run the following PowerShell commands from the repository root. You need Docker with Compose, a GitHub OAuth app, and API credentials for a chat model and an embedding model.

1. Create the local configuration.

   ```powershell
   if (!(Test-Path .env)) { Copy-Item .env.example .env }
   ```

2. In the GitHub OAuth app, set the authorization callback URL to `http://localhost:8501/auth/callback`. In `.env`, set `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`, `SESSION_SECRET` (a fresh random secret), `EMBEDDING_API_KEY` and `LLM_API_KEY`. Set `LLM_MODEL`, `LLM_BASE_URL`, `EMBEDDING_MODEL` and `EMBEDDING_BASE_URL` to values supported by your provider. The template supplies the local `APP_BASE_URL` and `SESSION_HTTPS_ONLY=false`. [Settings template](.env.example)

3. Start the stack. PostgreSQL with pgvector becomes healthy first. The migration service exits with code 0 before the worker and site start.

   ```powershell
   docker compose up -d --build
   docker compose ps -a
   ```

4. Open [the local site](http://localhost:8501), sign in with GitHub, choose **Repositories**, and add a public repository. Once its status is **ready**, open its chat and ask about a function. Click a line reference to inspect the pinned code, or **Show trace** to inspect the retrieved context. You can also upload documentation or a ZIP archive.

Stop the stack with `docker compose down`. The named PostgreSQL volume persists across restarts. When upgrading an older installation, run the following in its original Compose project **before recreating PostgreSQL**. Keep a backup and set `PR1_DATA_VOLUME` in the existing `.env` to the returned volume name.

```powershell
docker inspect (docker compose ps -q postgres) --format '{{range .Mounts}}{{if eq .Destination "/var/lib/postgresql/data"}}{{.Name}}{{end}}{{end}}'
```

## Reproduce the benchmarks

The CLI needs Git, Python 3.12 or newer and a migrated PostgreSQL/pgvector database. The following uses the running Compose database server on port 5433 and a dedicated database. Create `pr1_eval` once; on subsequent runs reuse it.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
docker compose exec -T postgres createdb -U pr1 pr1_eval
$env:DATABASE_URL = "postgresql+psycopg://pr1:pr1@localhost:5433/pr1_eval"
python -m alembic upgrade head
python -m app.eval prepare
python -m app.eval run              # end-to-end: 3 runs of 200 questions on 4 repositories, ~40 min, ~$0.40
python -m app.retrieval_bench       # retrieval only: reuses the index, no LLM calls
```

`prepare` fetches the four pinned public snapshots on first use and verifies its revision and labelled lines. `eval run` uses the configured providers and writes a new result; the gate reads the mean of three identical runs, since a single run moves by 1–2 points, and a completed series exits with code 1 when a quality threshold fails (`--repeat 1` for a quick single run, `--source sherlock` for one repository). `retrieval_bench` embeds the 80 questions once (cached under `.cache/`), downloads the cross-encoders on first use and writes [docs/evaluation-runs/retrieval-comparison.md](docs/evaluation-runs/retrieval-comparison.md); `--rerankers minilm` skips the slow models. In the site’s **Evaluation** tab, **Run evaluation** runs the same set for the signed-in user’s ready Sherlock source at the pinned revision. [Golden set](app/golden.yaml)

The images in this README are rebuilt with `python scripts/readme_assets.py chart` and, against a local site, `python scripts/readme_assets.py screens --user <id>` (needs Playwright); `demo --user <id>` records the GIF (asks the model once, needs ffmpeg).

## Development

For local development, run the worker with `python -m app.prepare` and the site with `streamlit run streamlit_app.py` in separate activated terminals against a migrated database. Before running tests, point `DATABASE_URL` at a **disposable PostgreSQL/pgvector server**: fixtures recreate `pr1_test` and `pr1_migrate`.

```powershell
python -m pytest -q -rs
ruff check
ruff format --check
```
