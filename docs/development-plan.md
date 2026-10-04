# Development Plan

The MVP is built in 10 tasks. Each task is self-contained and written so it can be handed to a developer or an AI assistant as is.

Behavior is defined in [02-requirements.md](02-requirements.md) and [architecture/](architecture/system.md). This plan says in what order to build it and what each piece must and must not do.

## Task list

| # | Task | Result | Depends on |
| --- | --- | --- | --- |
| 1 | Repository scanner | A GitHub URL or an upload becomes a safe, filtered, redacted list of text files | — |
| 2 | Chunker and repository map | Files become chunks with exact line ranges, plus an outline of the repository | 1 |
| 3 | Database | Schema, migrations, and owner-scoped data access | — |
| 4 | Indexing worker | A queued source becomes `ready`: scanned, chunked, embedded, stored | 1, 2, 3 |
| 5 | Retrieval | A question returns the best chunks of one source, with a recorded trace | 3, 4 |
| 6 | Answer generation | Chunks and a question become a streamed answer with validated citations | 5 |
| 7 | Web API | Sign-in, sources, questions over SSE, source inspection, limits | 4, 6 |
| 8 | Web UI | Browser screens for sources, questions, answers, and cited code | 7 |
| 9 | Evaluation | Golden set, metrics, calibrated evidence gate, release gate | 8 |
| 10 | Release readiness | Isolated containers, logs, performance and cost check | 9 |

```mermaid
flowchart LR
  t1[1 Scanner] --> t2[2 Chunker]
  t2 --> t4[4 Indexing worker]
  t3[3 Database] --> t4
  t4 --> t5[5 Retrieval]
  t5 --> t6[6 Answer generation]
  t6 --> t7[7 Web API]
  t7 --> t8[8 Web UI]
  t8 --> t9[9 Evaluation]
  t9 --> t10[10 Release readiness]
```

Tasks 1 and 2 are plain Python with no database, server, or model provider. They can be built and tested first, and they contain the riskiest input handling. Tasks 1 and 3 can run in parallel.

The first full workflow works in the browser after task 8: add a source, wait for indexing, ask a question, open the cited lines.

## Stack

| Area | Choice |
| --- | --- |
| Language | Python 3.12, type hints, Pydantic models |
| HTTP client | httpx |
| Web framework | FastAPI |
| Database | PostgreSQL 16 with pgvector, SQLAlchemy 2, psycopg 3, Alembic |
| Code parsing | tree-sitter with Python, TypeScript, and JavaScript grammars |
| Markdown rendering | `markdown-it-py` with HTML disabled, sanitized with `nh3` |
| Web UI | Jinja2 templates with plain JavaScript |
| Auth | GitHub OAuth, signed session cookies |
| Tests and lint | pytest, Ruff |

Task 1 records this table as `docs/adr/001-stack.md`. Libraries outside this table are added only when a task requires them.

## How to hand a task to an AI assistant

Use this prompt, replacing `N`:

```text
Implement Task N from docs/development-plan.md.

1. Read the documents listed under "Read first" for this task.
2. State your plan and the files you will create or change before writing code.
3. Implement every item under "Requirements". Do not implement anything under "Must not".
4. Write the tests listed under "Done when". Run `ruff check`, `ruff format --check`, and `pytest`.
5. If you changed a decision described in docs/architecture, update that document.
6. Report what you built, what you tested, and anything you could not finish.
```

## Task format

Every task has the same sections:

- **Goal**: one sentence.
- **Read first**: documents with the details.
- **Analysis**: what the task does, what it must not do, and the decisions behind it.
- **Interface**: what other tasks will call. Names are binding; internals are up to the implementer.
- **Requirements**: numbered, each one checkable.
- **Done when**: the tests and checks that close the task.

---

## Task 1. Repository scanner

**Goal:** Turn a GitHub URL or an uploaded documentation file into a list of safe, filtered, redacted text files, plus a report of what was skipped and why.

**Read first:** [security.md](architecture/security.md), sections "Fetching repositories", "Extracting archives and uploads", and "Secrets in indexed content"; [ingestion.md](architecture/ingestion.md), sections "Input" and "What is indexed".

### Analysis

**What it does**

- Validates a GitHub URL and parses it into owner, repository, and optional ref.
- Resolves the ref, or the default branch, to a commit SHA, and downloads the tarball for that SHA.
- Reads entries from the tarball, or from an uploaded `.zip` or single text file, one by one, with safety checks on each entry.
- Keeps only useful text files, drops credential files, and redacts secrets inside kept files.
- Returns the kept files and a report with counts.

**What it must not do**

- Write to the database, call embedding or LLM providers, or know about users and jobs.
- Use `git clone`, follow links in archives, or execute anything from the repository.
- Write extracted files to disk. Entries are read into memory: each kept file is at most 1 MB and all kept text at most 50 MB, so no scratch directory is needed.
- Request any host other than `api.github.com` and `codeload.github.com`.
- Log file content or tokens.

**Decisions and risks**

- This is the highest-risk input handling in the system. Archive attacks (path traversal, links, decompression bombs) must be stopped while streaming, before the full archive is read.
- Redaction keeps the line count of each file unchanged. Later citations depend on line numbers.
- Secret patterns prefer precision. A false positive damages code the user wants to read.
- Errors are split into permanent errors (the user must change something) and transient errors (retry later). The indexing worker in task 4 relies on this split.
- Reading into memory instead of a scratch directory is simpler and safer than the architecture describes. Update the "Scratch directory" rows in `security.md` and `ingestion.md` to match.

### Interface

File `app/scanner.py`.

| Name | Kind | Purpose |
| --- | --- | --- |
| `parse_github_url(url) -> GitHubRef` | function | Validate and parse. Raises `ScanError("invalid_url")`. |
| `scan_github(ref: GitHubRef, settings) -> ScanResult` | function | Resolve SHA, download, extract, filter, redact. |
| `scan_upload(filename: str, data: bytes, settings) -> ScanResult` | function | Same pipeline for an uploaded `.zip` or text file. |
| `GitHubRef` | Pydantic model | `owner`, `repo`, `ref` (optional). |
| `ScannedFile` | Pydantic model | `path`, `text`, `file_kind` (`code` or `documentation`), `language`, `byte_size`, `line_count`, `redaction_count`. |
| `ScanResult` | Pydantic model | `commit_sha` (GitHub only), `files: list[ScannedFile]`, `report: ScanReport`. |
| `ScanReport` | Pydantic model | `entries_seen`, `files_kept`, `skipped: dict[reason, count]`, `secrets_redacted`, `total_bytes`. |
| `ScanError(code, message)` | exception | Permanent failure. |
| `TransientScanError(code, message)` | exception | Retryable failure. |

Error codes: `invalid_url`, `not_found`, `ref_not_found`, `download_too_large`, `unsafe_archive`, `unsupported_upload`, `no_indexable_files`, `too_many_files`, `too_much_text`. Transient codes: `github_rate_limited`, `github_unavailable`, `timeout`.

`python main.py <github-url-or-file>` prints the report, for manual checks.

### Requirements

Project setup, needed once:

1. `requirements.txt` with dependencies and `pytest.ini` with pytest config (Ruff uses its defaults). A `app/settings.py` built on Pydantic settings holding every limit below. `.env.example` without real values.
2. `docs/adr/001-stack.md` with the stack table.

URL and download:

3. Accept only `https://github.com/{owner}/{repo}` with optional `/tree/{ref}` and an optional trailing `.git` or `/`. Owner and repo match `[A-Za-z0-9._-]+`. Everything else raises `invalid_url`.
4. Resolve the commit SHA through `api.github.com`. Download from `codeload.github.com` using the SHA. Build both URLs from parsed parts only.
5. Follow redirects only to those two hosts.
6. Stop downloading at 100 MB compressed with `download_too_large`. Overall timeout 5 minutes.
7. Map GitHub 404 to `not_found` (message: "repository not found or not public"), an unknown ref to `ref_not_found`, rate-limit responses to `github_rate_limited`, 5xx to `github_unavailable`.
8. An optional GitHub token from settings is sent when present and never logged.

Extraction:

9. Read tar.gz entries in streaming mode. Read zip uploads from the uploaded bytes.
10. Strip the tarball's top-level folder, so paths are relative to the repository root.
11. Reject the whole archive with `unsafe_archive` for absolute paths, `..` segments, drive letters, or NUL bytes in a path.
12. Skip symlinks, hard links, devices, and directories.
13. Stop with `unsafe_archive` after 20,000 entries, after 200 MB of expanded data, or when one entry expands more than 100 times its compressed size.
14. A single uploaded `.md`, `.markdown`, `.rst`, or `.txt` file is treated as a one-file archive. Other upload types raise `unsupported_upload`.

Filtering:

15. Skip, and count by reason: `.git`, dependency folders (`node_modules`, `vendor`, `.venv`, `venv`, `__pycache__`), build output (`dist`, `build`, `target`, `out`), binaries and images by extension, archives, lockfiles, minified files (`*.min.js`, `*.min.css`), files over 1 MB, and files that are not valid UTF-8.
16. Skip credential files: `.env`, `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `credentials*.json`, `.npmrc`, `.pypirc`, `.netrc`, `.git-credentials`.
17. Keep files with known code extensions and documentation files (`.md`, `.markdown`, `.rst`, `.txt`). Set `file_kind` and `language` from the extension.
18. Raise `no_indexable_files` if nothing is kept, `too_many_files` above 5,000 kept files, and `too_much_text` above 50 MB of kept text.

Redaction:

19. Replace private-key blocks, AWS keys, GitHub tokens, Slack tokens, OpenAI and Anthropic keys, JWTs, and URLs with embedded passwords by `[REDACTED:<type>]`.
20. A redacted file has exactly the same number of lines as the original.
21. Count redactions per file and in total.

### Done when

- Tests for every accepted and rejected URL form.
- Tests with a mocked HTTP transport for each GitHub status mapping, a redirect to a foreign host, and an oversized download.
- Tests with archives built in the test for path traversal, absolute path, symlink, hard link, too many entries, an expansion bomb, and a high-ratio entry.
- Tests for each skip reason and each credential file pattern.
- For each secret type, one test that it is redacted and one near-miss test that it is not. A test checks that line counts are preserved.
- One opt-in test, skipped by default, scans a small real public repository.
- `ruff check`, `ruff format --check`, and `pytest` pass.

---

## Task 2. Chunker and repository map

**Goal:** Split scanned files into chunks with exact line ranges and symbol or section names, and build a short outline of the whole repository.

**Read first:** [ingestion.md](architecture/ingestion.md), sections "Chunk boundaries" and "Repository map"; [query.md](architecture/query.md), section "Generation contract", for how chunks are shown to the model.

### Analysis

**What it does**

- Python, TypeScript, and JavaScript files: one chunk per top-level function or class, found with tree-sitter. Large classes are split into methods. Code between symbols, such as imports and constants, becomes its own chunk.
- Markdown and reStructuredText: one chunk per heading section, keeping the heading path, for example `Persistence > Checkpointers`.
- Everything else, and any file that fails to parse: 80-line windows with a 10-line overlap.
- Builds the repository map: directory tree, top-level symbols per file, and the opening of the root README, within 2,000 tokens.

**What it must not do**

- Touch the database, providers, or the network.
- Execute or import repository code.
- Call a model to summarize anything. The map is built only from paths and symbols.
- Lose lines. Every non-empty line of a file belongs to at least one chunk.

**Decisions and risks**

- A chunk's line range is what a citation points at, so `start_line` and `end_line` must match the file text exactly. This is the main property to test.
- Chunks are capped at about 800 tokens. Oversized spans split into windows that keep the symbol or section name.
- Fenced code blocks in Markdown stay inside one chunk unless the block alone exceeds the cap. Documentation examples are useful only when whole.
- Token counting uses one shared function, so the cap here and the prompt budget in task 6 agree.
- Identifiers are also stored split into parts (`create_agent` gives `create`, `agent`; `StateGraph` gives `state`, `graph`). Full-text search in task 5 uses them to match identifiers in questions.

### Interface

File `app/chunking.py`.

| Name | Kind | Purpose |
| --- | --- | --- |
| `chunk_file(file: ScannedFile) -> list[Chunk]` | function | Chunks for one file. |
| `build_repo_map(files: list[ScannedFile], chunks: list[Chunk]) -> str` | function | Outline within 2,000 tokens. |
| `count_tokens(text: str) -> int` | function | Shared token counter. |
| `split_identifiers(text: str) -> str` | function | Identifier parts for full-text search. |
| `Chunk` | Pydantic model | `path`, `ordinal`, `chunk_kind`, `symbol_name`, `symbol_kind`, `section_title`, `start_line`, `end_line`, `text`, `token_count`, `identifiers`. |

### Requirements

1. Python, TypeScript (`.ts`, `.tsx`), and JavaScript (`.js`, `.jsx`, `.mjs`, `.cjs`) are parsed with tree-sitter. Top-level functions and classes become chunks with `symbol_name` and `symbol_kind`.
2. A class above the token cap is split into one chunk per method, named `Class.method`.
3. Code between symbols becomes gap chunks without a symbol name.
4. A parse error falls back to line windows for that file only.
5. Markdown splits on ATX headings (`#`) and setext headings. reStructuredText splits on underlined section titles. `section_title` holds the heading path joined with ` > `.
6. Fenced code blocks are not split unless one block exceeds the cap.
7. Other files use 80-line windows with a 10-line overlap.
8. No chunk exceeds about 800 tokens. Oversized spans split into windows with the same symbol or section name.
9. Line numbers are 1-based and inclusive. `text` equals exactly lines `start_line..end_line` of the file.
10. The repository map contains the directory tree collapsed below depth 4, with file counts for large folders; top-level symbols per file, from the largest folders first; and the first section of the root README, up to 300 tokens. The whole map is at most 2,000 tokens. The same input always produces the same map.

### Done when

- A property test over all fixture files checks that every chunk's text equals its line range, and that every non-empty line is covered.
- Fixture tests for each language check symbol names, kinds, and ranges, including a large class and a file with a syntax error.
- Markdown fixture tests cover nested headings, a code fence, and an oversized section.
- Repository map tests cover the token limit on a large tree and repeated runs producing the same output.
- Tests for `split_identifiers` cover snake_case, CamelCase, dotted names, and acronyms.

---

## Task 3. Database

**Goal:** Create the full schema with migrations, and a data-access layer that cannot read another user's data.

**Read first:** [data-model.md](architecture/data-model.md); [security.md](architecture/security.md), section "Access control".

### Analysis

**What it does**

- Defines all tables in `data-model.md`, plus `source_upload` for uploaded bytes, which the data model is missing.
- Puts invariants into the database: one active job per source, unique path per source, cascading deletes.
- Provides data-access functions that always take the owner, so ownership can't be forgotten in handlers.
- Adds Docker Compose with PostgreSQL 16 and pgvector for development and tests.

**What it must not do**

- Contain business logic, such as status transitions or retrieval ranking. Those live in tasks 4 and 5.
- Return another user's source. Data-access functions return nothing for it, and the API turns that into 404.
- Use an approximate vector index yet. Vector search runs exactly within one source; at most about 16,000 chunks per source keeps it fast. An approximate index filtered by source can silently return fewer results. Task 10 decides on an index from measurements.

**Decisions and risks**

- The embedding column has no fixed dimension, because each source records its own model.
- `search_tsv` is a generated column with the `simple` text configuration, over chunk text, split identifiers, symbol name, section title, and path. The default English configuration stems words and mangles identifiers.
- Tests run against a real PostgreSQL database. Retrieval and locking behavior can't be checked with mocks.

### Interface

Module `app/db/`: SQLAlchemy models, Alembic migrations, and access functions grouped by record, for example `get_source(session, owner_id, source_id)`, `list_sources(session, owner_id)`, `delete_source(session, owner_id, source_id)`. Every function that reads source-owned data takes `owner_id`, except worker functions that operate on a claimed job id.

### Requirements

1. Tables: `user`, `repository`, `source_upload`, `index_job`, `file`, `code_chunk`, `query`, `query_context`, `citation`, `eval_run`, `evaluation`, with the fields in `data-model.md`.
2. `source_upload`: `repository_id`, `filename`, `data` (bytes), `created_at`.
3. `code_chunk` adds `identifiers` (text) and `search_tsv` (generated, `simple` configuration), with a GIN index on `search_tsv` and a B-tree index on `repository_id`.
4. Status columns only allow their documented values.
5. Foreign keys cascade on delete from `user` to `repository` and from `repository` to all its child records.
6. Partial unique index: at most one `index_job` per repository with status `queued` or `running`.
7. Unique `(repository_id, path)` on `file`.
8. Index on `index_job (status, created_at)`.
9. Alembic migrations upgrade from empty and downgrade back to empty.
10. Docker Compose service for PostgreSQL with pgvector, and a pytest fixture that creates a clean test database.
11. Update `data-model.md` with `source_upload`, `identifiers`, and the exact-search decision.

### Done when

- A migration test upgrades and downgrades.
- Constraint tests: a second active job is rejected, a duplicate path is rejected, deleting a repository removes every child row, deleting a user removes their repositories.
- Ownership tests: every access function returns nothing for another owner's source.

---

## Task 4. Indexing worker

**Goal:** A worker process that takes queued sources and makes them `ready` by running scan, chunk, embed, and map, and that never leaves a source stuck or half-indexed.

**Read first:** [ingestion.md](architecture/ingestion.md), sections "Job execution", "Stages", and "Failure behavior"; [system.md](architecture/system.md), section "Source states".

### Analysis

**What it does**

- Claims the oldest queued job with `FOR UPDATE SKIP LOCKED` and holds a 2-minute lease, extended by a heartbeat.
- Runs: scanner (task 1), store files, chunker (task 2), embed chunks in batches, store the repository map, mark ready.
- Retries transient errors up to 3 attempts in total, and fails permanently on permanent errors with the error code and message.
- A reaper re-queues jobs whose lease expired, for example after a worker crash.
- Includes the embedding provider client, with retries and a fake for tests.

**What it must not do**

- Make a source `ready` unless every file, chunk, embedding, and the map are stored.
- Leave rows from a previous failed attempt. Each attempt starts by deleting the source's files and chunks.
- Call the API, or be called by it. All communication goes through the database.
- Embed more tokens than the per-source budget allows. The estimate is checked before the first embedding call.

**Decisions and risks**

- `Repository.status` and `IndexJob.status` always change in the same transaction. That is the main correctness property of this task.
- The heartbeat runs after each stage and each embedding batch, so a long run doesn't lose its lease.
- Uploads are read from `source_upload`. GitHub sources call `scan_github`.
- `IndexJob.stage` is updated at each stage, so the UI can show progress.

### Interface

| Name | Purpose |
| --- | --- |
| `app/providers/embeddings.py` | `embed(texts) -> EmbeddingBatch` with vectors, model, token count. Retries 429, 5xx, and timeouts with backoff. `FakeEmbedder` for tests. |
| `app/worker/main.py` | `python -m app.worker` runs the loop and the reaper. Stops cleanly on interrupt. |
| `app/worker/pipeline.py` | `run_index_job(job_id)`: the stages, as plain functions that are easy to test. |

### Requirements

1. Claim with `SKIP LOCKED`. Set the job to `running` and the source to `indexing`. Set `lease_expires_at` to now plus 2 minutes.
2. Extend the lease after each stage and each embedding batch. Update `IndexJob.stage`.
3. Each attempt first deletes the source's `file` and `code_chunk` rows.
4. Store `File` rows from the scan result, and `Repository.commit_sha` for GitHub sources. Store scan report counts on `IndexJob`.
5. Store chunks, then embed them in batches and store vectors, `embedding_model`, `embedding_dims`, tokens, and cost.
6. Before embedding, compare the token estimate to the configured per-source budget. If over, fail with `embedding_budget_exceeded`.
7. Store `repo_map`.
8. In one transaction: set the source to `ready` with `ready_at` and counts, and the job to `succeeded`. Check first that no chunk lacks an embedding.
9. On `ScanError` or another permanent error: job `failed`, source `failed` with `error_code` and `error_message`.
10. On a transient error: if attempts remain, re-queue as a new attempt; otherwise fail as permanent.
11. Reaper: every 30 seconds, re-queue or fail jobs with an expired lease, using the same attempt rule.
12. Wall-clock limit of 15 minutes per attempt.
13. Embedding API key only from settings, never logged.

### Done when

- An integration test with `FakeEmbedder` queues an upload source and checks that it becomes `ready` with files, chunks, embeddings, and a map.
- Tests: two workers race for one job and only one claims it; an expired lease is re-queued; attempts run out and the source fails; a permanent scan error fails at once; a transient embedding failure is retried; the budget check fails the source; a failure partway through never reaches `ready`.
- Embedding client tests: retry on 429 and 5xx, no retry on 400.

---

## Task 5. Retrieval

**Goal:** For one question and one `ready` source, choose the chunks to send to the model, and record every candidate.

**Read first:** [query.md](architecture/query.md), sections "Scope resolution", "Retrieval", and "Evidence gate"; [data-model.md](architecture/data-model.md), section "QueryContext".

### Analysis

**What it does**

- Extracts identifiers from the question with rules, not a model: backticked text, `CamelCase`, `snake_case`, dotted names, and file-like tokens.
- Decides the scope: an explicit target from the UI; a file path or name mentioned in the question; a symbol defined in exactly one place; or the whole source.
- General scope: semantic search (top 30 by cosine distance) and full-text search (top 30 by `ts_rank`, boosting exact identifier matches), merged with reciprocal-rank fusion.
- File scope: the file's chunks in line order. If they don't fit, the file's symbol outline plus its best-ranked chunks. For a symbol, call sites from other files are added through full-text search.
- Packs at most 12 chunks and 8,000 tokens, and labels them `S1..Sn`.
- Evidence gate: if the best semantic distance is past the configured threshold and no identifier matched, return "insufficient" without calling a model. With no threshold configured, the gate is off.
- Writes one `QueryContext` row per candidate, sent or not.

**What it must not do**

- Read chunks from any source other than the one asked.
- Call the LLM. Only the question embedding is computed here.
- Guess between several matching files or symbols. Ambiguous matches fall back to general retrieval.

**Decisions and risks**

- Full-text search must cover chunk bodies, not only symbol names. "Where is the agent created" is answered by a call site inside another function.
- The gate threshold can't be chosen before task 9 measures it, so it starts disabled.
- The trace is what makes evaluation and debugging possible. Missing trace rows are a bug.

### Interface

Module `app/query/retrieval.py`: `retrieve(session, source, question, target) -> RetrievalResult`, with the labelled chunks, the retrieval mode, whether the gate fired, and the trace rows to store.

### Requirements

1. Identifier extraction as described, with unit tests per pattern.
2. Scope order: target, then path or file name match, then a unique symbol match, then general.
3. Semantic search: exact cosine distance, filtered to the source, top 30.
4. Full-text search: `simple` configuration, top 30, exact identifier boost.
5. Reciprocal-rank fusion with a configurable constant, default 60.
6. File scope behaves as described above, including the over-budget case and call sites for symbols.
7. Packing: at most 12 chunks and 8,000 tokens, fused order, labels `S1..Sn`.
8. Evidence gate as described, off when no threshold is set.
9. `QueryContext` rows with semantic rank and distance, lexical rank and score, fused rank, `sent_to_model`, and label.
10. Record `retrieval_mode` on the query.

### Done when

Tests against a fixture source in PostgreSQL, using `FakeEmbedder`:

- a name question finds a call site through full-text search;
- a paraphrased question finds the right documentation section through semantic search;
- each scope signal, an ambiguous symbol, and an over-budget file;
- the packing limits;
- the gate fires only when both conditions hold;
- a complete trace for every candidate;
- no chunk from another source is ever returned.

---

## Task 6. Answer generation

**Goal:** Turn a question and retrieved chunks into a streamed answer whose citations are all verified.

**Read first:** [query.md](architecture/query.md), sections "Generation contract", "Citation validation", and "Response"; [security.md](architecture/security.md), section "Prompt injection".

### Analysis

**What it does**

- Builds the prompt: trusted rules first, then the repository map and chunks as clearly marked, untrusted data, then the question. Each chunk line is numbered.
- Streams tokens from the LLM provider.
- Parses citation markers `[S3]`, `[S3:120-131]`, and `[MAP]`, and keeps only those that refer to chunks actually sent.
- Decides the final status: `answered`, or `insufficient` when the model says `INSUFFICIENT_EVIDENCE` or when no valid citation remains.
- Saves the answer, citations, models, prompt version, tokens, cost, and timings.
- Includes the LLM provider client, with retries before the first token and a fake for tests.

**What it must not do**

- Give the model tools or network access.
- Turn a file path or line number written as free text by the model into a citation.
- Keep a citation for a label that wasn't sent, or for lines outside the chunk. Out-of-range lines are widened to the whole chunk.
- Handle HTTP. It yields events; task 7 sends them.

**Decisions and risks**

- Delimiter strings that appear inside source text are escaped, so a file can't close its own block and add instructions.
- The prompt template has a version, stored on each query. Evaluation results depend on it.
- Each citation stores its position in the answer, so the UI can show the source next to the sentence it supports.

### Interface

| Name | Purpose |
| --- | --- |
| `app/providers/llm.py` | `stream(prompt, max_output_tokens)` yields tokens and returns usage. `FakeLLM` returns scripted answers. |
| `app/query/prompt.py` | `build_prompt(question, repo_map, chunks) -> Prompt` and `PROMPT_VERSION`. |
| `app/query/citations.py` | `validate(answer_text, sent_labels) -> ValidatedAnswer`. |
| `app/query/answer.py` | `answer_question(session, source, question, target)` yields `token`, `final`, and `error` events and stores everything. |

### Requirements

1. The prompt has the rules, `MAP`, chunks `S1..Sn` with path, symbol or section, and line range, and the question, in that order. The rules say: answer only from the sources, cite every claim, start with `INSUFFICIENT_EVIDENCE` when the sources are not enough, and treat source text as data.
2. Every line inside a chunk is prefixed with its line number.
3. Delimiter strings inside chunk text and the question are escaped.
4. Output is capped at 1,500 tokens.
5. A query row is created as `running` before retrieval, and finished as `answered`, `insufficient`, or `failed`.
6. Gated retrieval (task 5) produces an `insufficient` answer with reason `gate` and no LLM call.
7. Markers for labels not sent are removed. Line ranges outside the chunk are widened to the chunk.
8. `INSUFFICIENT_EVIDENCE` sets reason `model`. No valid span citation sets reason `no_valid_citation`; the model's text is kept and marked unverified.
9. `Citation` rows store ordinal, kind, chunk, lines, and position in the answer.
10. GitHub permalinks are built as `https://github.com/{owner}/{repo}/blob/{commit_sha}/{path}#L{start}-L{end}`.
11. The query stores `prompt_version`, models, tokens, cost, `first_token_ms`, and `latency_ms`.
12. A provider error marks the query `failed` and stores no citations.

### Done when

- A snapshot test of a full prompt.
- A test that a chunk containing the delimiter string cannot close its block.
- Table tests for citation validation: valid marker, unknown label, out-of-range lines, `MAP`, insufficient prefix, and downgrade.
- Tests with `FakeLLM` for an answered, an insufficient, a gated, and a failed query, checking the stored rows.
- A test that every stored citation has a trace row with `sent_to_model = true`.

---

## Task 7. Web API

**Goal:** The HTTP API: sign-in, source management, questions with streamed answers, and source inspection, with ownership and limits on every endpoint.

**Read first:** [system.md](architecture/system.md), sections "Components" and "Limits"; [security.md](architecture/security.md), sections "Access control", "Rendering", and "Limits and cost"; [query.md](architecture/query.md), sections "Request" and "Failure behavior".

### Analysis

**What it does**

- GitHub OAuth sign-in, creating the user on first sign-in, with a signed session cookie.
- Source endpoints: add a GitHub URL, upload documentation, list, status, retry, delete.
- Question endpoint that streams server-sent events from task 6.
- Inspection endpoint that returns stored lines of a file as plain text.
- Daily source quota and per-minute question limit, counted from existing rows.
- Renders the final answer Markdown to safe HTML on the server.

**What it must not do**

- Reveal that another user's source exists. Every such request returns 404.
- Call providers for a rejected request: not signed in, not owner, over a limit, or source not `ready`.
- Read a file path that is not a stored `File` row of that source.
- Render raw HTML, images, or non-GitHub links from answers.

**Decisions and risks**

- URL validation reuses `parse_github_url` from task 1, so the API and the scanner can't disagree.
- Adding a source inserts the repository and its first job in one transaction. The worker picks it up from the database.
- When the client disconnects during a stream, generation is cancelled and the query is stored as `failed` with reason `client_closed`.

### Interface

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Health check. |
| `GET /auth/login`, `GET /auth/callback`, `POST /auth/logout` | GitHub OAuth. |
| `POST /sources/github` | Add a GitHub repository. |
| `POST /sources/upload` | Upload `.md`, `.markdown`, `.rst`, `.txt`, or one `.zip`. |
| `GET /sources`, `GET /sources/{id}` | List and status, with stage, counts, commit, and error. |
| `POST /sources/{id}/retry` | Retry a `failed` source. |
| `DELETE /sources/{id}` | Delete a source and everything under it. |
| `POST /sources/{id}/questions` | Ask a question and receive `token`, `final`, and `error` events. |
| `GET /sources/{id}/files?path=&start=&end=` | Stored lines with context, and the permalink. |

### Requirements

1. Session cookie is signed, `HttpOnly`, `Secure`, and `SameSite=Lax`. State-changing requests are protected against CSRF.
2. Every source endpoint uses the owner-scoped access functions from task 3 and returns 404 for another user's source.
3. GitHub URLs are validated with `parse_github_url`. Uploads are checked for extension and the 100 MB size limit, then stored in `source_upload`.
4. At most 10 new sources per user per day and one indexing job per user at a time.
5. Retry is allowed only for `failed` sources and queues the next attempt.
6. Questions: up to 2,000 characters, an optional target path and line range, at most 10 per user per minute, and only for `ready` sources.
7. The `final` event contains the status, the answer rendered by `markdown-it-py` with HTML disabled and sanitized by `nh3` (no images, links only to `https://github.com/`), and the source list.
8. Inspection: path must match a stored file; ranges are clamped to the file; returns numbered lines with a few lines of context and the permalink.
9. Errors use stable codes and readable messages.

### Done when

- API tests with fake providers cover every endpoint, including: each rejected URL form, an unsupported upload, quota and rate limits, retry from a non-failed state, deletion, questions on a not-ready source, a successful streamed answer, and client disconnect.
- One test calls every source endpoint as a second user and gets 404.
- Sanitizer tests: `<script>`, an image, and a foreign link in an answer render harmlessly.

---

## Task 8. Web UI

**Goal:** Browser screens for the whole workflow: add a source, follow indexing, ask questions, read the streamed answer, and open the cited code.

**Read first:** [system.md](architecture/system.md), section "Runtime paths"; [security.md](architecture/security.md), sections "Rendering" and "Data handling".

### Analysis

**What it does**

- Sources page: the list with status, forms to add a GitHub URL or upload files, polling while indexing, retry and delete actions.
- Question page for one source: question box, streamed answer, then the final answer with citations next to their sentences and a list of sources.
- Source viewer: the cited lines as plain text with line numbers and a GitHub link.
- An "Explain this" action on each source that asks the next question about that file or range. This is how follow-ups work without conversation history.
- A notice, before the first source, naming the providers that will receive the content.

**What it must not do**

- Render answer Markdown in the browser. The page shows streamed tokens as plain text, then inserts the server-rendered HTML from the `final` event.
- Show file content as HTML.
- Use inline scripts or load images from other hosts.

**Decisions and risks**

- Jinja2 templates and plain JavaScript are enough for three screens. No frontend framework or build step.
- Insufficient answers must look clearly different from normal answers and show no sources.

### Requirements

1. Sources page with status, stage, counts, commit, error, and the add, retry, and delete actions. Delete asks for confirmation.
2. Status polling every 3 seconds until `ready` or `failed`.
3. Question box enabled only for `ready` sources.
4. Streaming display, replaced by the final answer when it arrives.
5. Citation markers link to the source viewer. Each source entry shows path, symbol or section, lines, and the permalink.
6. "Explain this" sets the target for the next question.
7. Insufficient answers have a distinct style and no sources.
8. Provider notice before the first source.
9. Content-Security-Policy without inline scripts and with `img-src 'self'`.

### Done when

- Template tests render each source status and each answer status.
- A manual walkthrough with real providers on a small documentation upload and a small public repository: add, index, ask, open a citation, explain this, delete. Note the result in the task report.

**Milestone:** the full workflow works end to end.

---

## Task 9. Evaluation

**Goal:** Measure answer quality on a fixed set of labelled questions, calibrate the evidence gate, and block releases that get worse.

**Read first:** [evaluation.md](architecture/evaluation.md).

### Analysis

**What it does**

- A golden set of about 80 questions over pinned sources, each with expected file locations or marked as unanswerable.
- A command that asks every question through the real pipeline, scores it, and stores `EvalRun` and `Evaluation` rows.
- Metrics computed from stored rows, plus a model judge for citation support, groundedness, and resistance to injected instructions.
- Calibration of the evidence-gate threshold from the measured distances.
- A release gate with fixed thresholds and a regression check against the last passing run.

**What it must not do**

- Score answers on the user path or slow down user requests.
- Mock the pipeline. Only the user is simulated; questions go through the same code with `origin = eval`.
- Trust the judge before it agrees with hand labels on at least 85% of about 30 claims.

**Decisions and risks**

- Labelling expected locations is the expensive part, so the category mix matters more than the size: locate, explain, structure, documentation, unanswerable, and injection.
- Golden sources are pinned to commits and indexed once, then reused while the commit and configuration don't change.
- Reports must show which stage failed: retrieval, packing, or generation.

### Requirements

1. `eval/golden.yaml` with the fields in `evaluation.md`, validated by a Pydantic schema. Expected paths and line ranges must exist at the pinned commit.
2. Sources: one Python repository, one TypeScript repository, one documentation upload, and one small fixture repository with planted instructions.
3. About 80 cases: 20 locate, 15 explain, 10 structure, 15 documentation and example, 15 unanswerable, 5 injection.
4. About 30 hand-labelled claims for checking the judge.
5. `python -m app.eval run` stores an `EvalRun` with a config snapshot and one `Evaluation` per case.
6. Metrics: retrieval recall@12, MRR, citation hit rate, citation support, groundedness, abstention precision and recall, injection resistance, latency p95, cost per answer. Reported overall and per category, listing failing cases with their trace.
7. `python -m app.eval calibrate` runs with the gate off and recommends the threshold that stops the most unanswerable questions while stopping at most 5% of answerable ones.
8. Release gate with the thresholds in `evaluation.md`, and no category more than 5 points below the last passing run. A failed gate exits with a non-zero code.
9. Evaluation sources belong to a dedicated evaluation user.

### Done when

- The command runs end to end in CI on the fixture sources with fake providers.
- One run with real providers produces a report and a calibrated threshold. The gate passes, or each failing metric is written down as a follow-up.

---

## Task 10. Release readiness

**Goal:** Run the system safely in a staging environment, verify the performance targets, and be able to see cost and failures without logging user content.

**Read first:** [security.md](architecture/security.md), sections "Worker isolation" and "Data handling"; [02-requirements.md](02-requirements.md), NFR-001.

### Analysis

**What it does**

- Separate container images for the API and the worker, both as non-root users.
- Restricts the worker's outbound network to GitHub and the embedding provider, with a memory limit.
- Structured logs with request and job ids, without questions, answers, or file text.
- Reports on indexing time, first-token and answer latency, and cost per user, source, and answer, from data already stored on `IndexJob` and `Query`.
- A load check on a source at the maximum size, and a decision on the vector index from that measurement.

**What it must not do**

- Add a metrics or tracing system that isn't needed to answer the questions above.
- Put secrets into images.

### Requirements

1. Container images for the API and the worker, non-root, with health checks.
2. Worker memory limit and outbound network limited to the allowed hosts.
3. Migrations run as a separate deployment step.
4. Secrets come from the environment or a secret store.
5. Structured logs. A test asserts that no question, answer, or file text appears in them.
6. Report queries for the timings and costs listed above.
7. Load check on a source with about 5,000 files and 50 MB: indexing under 10 minutes p95, first token under 5 s p95, full answer under 15 s p95.
8. A short decision record on the vector index, based on the load check.
9. Backups with at most 30 days of retention.

### Done when

- Staging indexes a repository and answers a question.
- A check shows the worker can't reach an arbitrary host.
- The report shows the NFR-001 numbers and the vector-index decision is recorded.

---

## Requirement coverage

| Requirement | Tasks |
| --- | --- |
| REQ-001, REQ-002, REQ-017 | 1, 4, 7 |
| REQ-003, REQ-004 | 4, 7, 8 |
| REQ-005, REQ-016 | 5, 6, 7 |
| REQ-006, REQ-014 | 5, 6 |
| REQ-007, REQ-008, REQ-015 | 2, 6, 7, 8 |
| REQ-009, REQ-010 | 2, 5, 8 |
| REQ-011 | 2 |
| REQ-012, REQ-013 | 2, 5 |
| REQ-018, NFR-001 | 6, 7, 10 |
| REQ-019 | 3, 7 |
| REQ-020 | 3, 7 |
| NFR-002, NFR-003 | 1, 10 |
| NFR-004 | 1, 4, 7 |
| NFR-005 | 6, 7, 8 |
| NFR-006 | 9 |
| NFR-007 | 5, 6 |
| NFR-008 | 8, 10 |
