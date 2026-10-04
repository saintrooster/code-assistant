# Development Plan

This plan breaks the MVP into tasks that can each be implemented, tested, and reviewed on their own. Each task has an analysis and a list of requirements. The source of truth for behavior is [02-requirements.md](02-requirements.md) and the documents in [architecture/](architecture/system.md).

## How to use this plan

- Tasks are ordered so that each one builds on finished, tested work.
- The first end-to-end slice is working after Phase 2: upload documentation, index it, ask a question, get a cited answer in the browser. GitHub repositories and code-aware features come after that.
- Each task lists its dependencies. A task starts only when they are done.
- "Done when" is the acceptance check for the task. Do not mark a task done without running those checks.
- If a task changes an architectural decision, the matching document in `docs/architecture/` is updated in the same change.

## Phases

```mermaid
flowchart LR
  p0[Phase 0: Foundation] --> p1[Phase 1: Documentation ingestion]
  p1 --> p2[Phase 2: Questions and answers]
  p2 --> slice((First end-to-end slice))
  slice --> p3[Phase 3: Code understanding]
  slice --> p4[Phase 4: Evaluation]
  p3 --> p4
  p4 --> p5[Phase 5: Release readiness]
```

| Phase | Tasks | Outcome |
| --- | --- | --- |
| 0. Foundation | T01–T04 | Project runs locally, schema exists, users can sign in, providers are callable |
| 1. Documentation ingestion | T05–T10 | An uploaded documentation set becomes a `ready` source |
| 2. Questions and answers | T11–T17 | A user asks a question in the browser and gets a streamed, cited answer |
| 3. Code understanding | T18–T22 | GitHub repositories, symbols, repository map, scoped questions, evidence gate |
| 4. Evaluation | T23–T25 | Golden set, metrics, calibrated gate, release gate |
| 5. Release readiness | T26–T27 | Isolated worker, deployment, observability, verified performance and cost |

## Task dependencies

```mermaid
flowchart TD
  T01[T01 Skeleton] --> T02[T02 Schema]
  T01 --> T04[T04 Providers]
  T02 --> T03[T03 Auth]
  T03 --> T05[T05 Source API]
  T02 --> T06[T06 Worker and queue]
  T06 --> T07[T07 Safe extraction]
  T07 --> T08[T08 Filter and redaction]
  T08 --> T09[T09 Chunking]
  T09 --> T10[T10 Embedding and ready]
  T04 --> T10
  T05 --> T10
  T10 --> T11[T11 Retrieval]
  T11 --> T12[T12 Generation]
  T12 --> T13[T13 Citations]
  T13 --> T14[T14 Question API]
  T14 --> T15[T15 Inspection API]
  T05 --> T16[T16 UI sources]
  T14 --> T17[T17 UI questions]
  T15 --> T17
  T16 --> T17
  T07 --> T18[T18 GitHub fetcher]
  T09 --> T19[T19 Symbol chunking]
  T19 --> T20[T20 Repository map]
  T12 --> T20
  T19 --> T21[T21 Scope resolver]
  T11 --> T21
  T11 --> T22[T22 Evidence gate]
  T17 --> T23[T23 Golden set]
  T18 --> T23
  T23 --> T24[T24 Eval command]
  T24 --> T25[T25 Calibration and release gate]
  T22 --> T25
  T25 --> T26[T26 Isolation and deployment]
  T25 --> T27[T27 Observability and performance]
```

## Technology decisions to confirm

The architecture deliberately leaves these choices open. T01 proposes them and records them in an ADR. Each choice is the smallest option that covers a current requirement.

| Area | Proposal | Reason |
| --- | --- | --- |
| Language | Python 3.12 | Project rules |
| Web framework | FastAPI | Pydantic validation, async, native server-sent events support through streaming responses |
| Database access | SQLAlchemy 2 with psycopg 3, Alembic migrations | Plain SQL is needed for `SKIP LOCKED`, `tsvector`, and pgvector; SQLAlchemy allows it without fighting the ORM |
| Database | PostgreSQL 16 with pgvector | Architecture decision |
| Web UI | Server-rendered Jinja2 templates with a small amount of plain JavaScript for polling and streaming | No build step and no frontend framework for two screens |
| Markdown rendering | Server side: `markdown-it-py` with HTML disabled, then sanitized with `nh3` | Untrusted output is never rendered by browser-side Markdown |
| Code parsing | tree-sitter with Python, TypeScript, and JavaScript grammars | Architecture decision |
| Token counting | The tokenizer matching the chosen models | Context budget and chunk caps are in tokens |
| Authentication | GitHub OAuth with signed session cookies | Standard identity provider; every user of a GitHub-focused tool has an account |
| Model providers | One embedding provider and one LLM provider, chosen by config | Architecture allows any; a thin client per provider |
| Tests | pytest, with a PostgreSQL test database | Project rules; retrieval behavior cannot be tested against a mock database |
| Lint and format | Ruff | Project rules |

## Gaps in the architecture found while planning

These are resolved inside the tasks listed, and the documents are updated in the same change.

| Gap | Resolution | Task |
| --- | --- | --- |
| Uploaded documentation bytes have no storage location. The ingestion sequence reads them from the database, but the data model has no table for them. | Add a `SourceUpload` table: repository id, file name, bytes. Delete it with the source. | T02, T05 |
| A global HNSW index filtered by `repository_id` can return fewer than 30 results, because pgvector filters after the approximate search. | Start with exact vector search restricted to one source. At most about 16,000 chunks per source keeps this fast. Add HNSW with iterative scans only if T27 measurements require it. | T02, T11 |
| The default full-text configuration stems English words and may split or mangle identifiers like `create_agent` or `StateGraph`. | Use the `simple` configuration, and index an identifier field with names split into their parts as well as the original token. | T02, T11 |
| The embedding budget per source has no value. | Define it as a configured token limit and fail the source before the embed stage when the estimate exceeds it. | T10 |
| Rate limits need state. | Count rows: `Query` rows in the last minute and `Repository` rows in the last day per owner. No new store. | T05, T14 |

---

## Phase 0: Foundation

### T01. Project skeleton, configuration, and tooling

**Goal:** A runnable, empty application with the agreed structure, configuration, and checks.

**Analysis**

- Every later task depends on a fixed layout, so module boundaries are decided here. Project rules require business logic to be separate from API and infrastructure code.
- Proposed layout: `app/api` (HTTP), `app/ingestion` (pipeline stages), `app/query` (retrieval, generation, citations), `app/db` (models, migrations, queries), `app/providers` (embedding and LLM clients), `app/web` (templates and static files), `app/worker` (job loop), `app/eval` (evaluation command), `tests/`.
- Configuration must come from the environment and must not hard-code secrets or paths. All limits from the architecture become config values, so tests can set small limits.
- Local development needs PostgreSQL with pgvector. A Docker Compose file with one database service is the smallest setup.

**Requirements**

- [ ] `pyproject.toml` with runtime and development dependencies, Ruff config, and pytest config.
- [ ] A settings module built on Pydantic settings. It holds every limit from [system.md](architecture/system.md) and [security.md](architecture/security.md), provider names, model names, and the database URL.
- [ ] `.env.example` lists every variable without real values. `.env` is ignored by git.
- [ ] Docker Compose runs PostgreSQL 16 with pgvector.
- [ ] The API process starts and serves `GET /health`.
- [ ] The worker process starts and exits cleanly on interrupt.
- [ ] ADR-001 records the technology decisions table above.

**Depends on:** nothing.

**Done when:** `ruff check`, `ruff format --check`, and `pytest` pass; `/health` returns 200 against the Compose database.

### T02. Database schema and migrations

**Goal:** All tables, constraints, and indexes from [data-model.md](architecture/data-model.md), created by migrations.

**Analysis**

- The schema encodes several invariants that later code relies on, so they belong in the database rather than only in code:
  - at most one active job per source: a partial unique index;
  - unique file path per source;
  - cascading deletes from `Repository` and `User` (REQ-020).
- The embedding column must allow the dimension of the configured model. Because a source keeps its model, the column is declared without a fixed dimension and searched exactly within one source. See the HNSW gap above.
- `search_tsv` is a generated column over chunk text, symbol name, section title, path, and a split-identifier field, using the `simple` configuration.
- `SourceUpload` is added here to hold uploaded bytes.

**Requirements**

- [ ] Tables: `user`, `repository`, `source_upload`, `index_job`, `file`, `code_chunk`, `query`, `query_context`, `citation`, `eval_run`, `evaluation`.
- [ ] Every field in [data-model.md](architecture/data-model.md), with status fields constrained to their allowed values.
- [ ] Foreign keys with `ON DELETE CASCADE` along the ownership chain.
- [ ] Partial unique index: one `queued` or `running` `index_job` per repository.
- [ ] Unique `(repository_id, path)` on `file`.
- [ ] GIN index on `code_chunk.search_tsv`. B-tree index on `code_chunk.repository_id`.
- [ ] Index on `index_job (status, created_at)` for claiming.
- [ ] Migrations upgrade from empty and downgrade back to empty.
- [ ] `data-model.md` is updated with `SourceUpload`, the identifier field, and the indexing decision.

**Depends on:** T01.

**Done when:** migration tests run upgrade and downgrade, and constraint tests prove that a second active job and a duplicate path are rejected and that deleting a repository removes every child row.

### T03. Authentication and ownership scoping

**Goal:** Every request has an authenticated user, and every data access is scoped to that user (REQ-019).

**Analysis**

- Ownership must be impossible to forget. Instead of filtering in each handler, all repository-scoped reads go through one function that takes the current user and a source id and returns the source or raises not found.
- Not found, not forbidden, for another user's source, so ids can't be probed.
- GitHub OAuth creates the `User` on first sign-in. Sessions are signed cookies, so no session table is needed.
- Tests need to act as different users without OAuth. A test-only login override is enough.

**Requirements**

- [ ] GitHub OAuth sign-in and sign-out. `User` is created on first sign-in.
- [ ] Signed, `HttpOnly`, `Secure`, `SameSite=Lax` session cookie.
- [ ] A dependency that returns the current user or 401.
- [ ] One ownership helper used by every endpoint that takes a source id. Another user's source returns 404.
- [ ] CSRF protection on state-changing form posts.
- [ ] Test fixture that signs in as a given user.

**Depends on:** T02.

**Done when:** tests show that user B gets 404 for user A's source on every source endpoint added later. This test is extended by each later task that adds an endpoint.

### T04. Provider clients for embeddings and the LLM

**Goal:** Thin clients for the embedding and LLM providers, with retries, usage accounting, and test fakes.

**Analysis**

- Ingestion, querying, and evaluation all call providers, so the retry rules and error classes are shared.
- Errors must be classified as transient (429, 5xx, timeout) or permanent (4xx, invalid input), because the job and the query handle them differently.
- The LLM client streams tokens and reports input tokens, output tokens, and cost at the end.
- Tests must never call real providers. Deterministic fakes are needed: a fake embedder that maps text to stable vectors, and a fake LLM that returns scripted answers.

**Requirements**

- [ ] Embedding client: embeds a batch of texts, returns vectors, model name, and token count.
- [ ] LLM client: streams tokens for a prompt with a maximum output token setting, and returns usage when finished.
- [ ] Exponential backoff with jitter for transient errors, with a configurable attempt count.
- [ ] `TransientProviderError` and `PermanentProviderError`.
- [ ] Cost calculated from configured prices per model.
- [ ] API keys come only from settings and never appear in logs or exceptions.
- [ ] Fake embedder and fake LLM for tests.

**Depends on:** T01.

**Done when:** unit tests cover retry on 429 and 5xx, no retry on 400, cost calculation, and stream cancellation.

---

## Phase 1: Documentation ingestion

### T05. Source API: create, status, retry, delete

**Goal:** Users can submit a GitHub URL or a documentation upload, see its status, retry a failure, and delete a source (REQ-001, REQ-002, REQ-004, REQ-017, REQ-020).

**Analysis**

- Validation happens before any row is created, so a rejected request leaves nothing behind. The URL is parsed into owner, repository, and optional ref. Nothing else from the user's string is kept.
- Uploads are validated by extension and compressed size, then stored in `SourceUpload`. The archive contents are checked later by the worker (T07), because they can only be checked while extracting.
- Accepting a GitHub URL here is fine even before T18. The job will fail with a clear "not supported yet" error until the fetcher exists.
- Quotas are counted from existing rows.
- Delete cascades through the database, so one statement removes everything.

**Requirements**

- [ ] `POST /sources/github` accepts only `https://github.com/{owner}/{repo}` with an optional `/tree/{ref}`; owner and repo match `[A-Za-z0-9._-]+`.
- [ ] `POST /sources/upload` accepts `.md`, `.markdown`, `.rst`, `.txt`, or one `.zip`, within the compressed size limit.
- [ ] Both create `Repository` in `pending` and an `IndexJob` in `queued` in one transaction.
- [ ] Daily source quota and one concurrent indexing job per user, checked before insert.
- [ ] `GET /sources` lists the caller's sources. `GET /sources/{id}` returns status, stage, counts, commit, and error.
- [ ] `POST /sources/{id}/retry` is allowed only for `failed` and creates the next attempt.
- [ ] `DELETE /sources/{id}` removes the source and all child rows, including the upload.
- [ ] Errors use stable error codes and human-readable messages.

**Depends on:** T03.

**Done when:** API tests cover every rejected URL form, unsupported uploads, quota exhaustion, retry from a non-failed state, deletion cascade, and cross-user 404.

### T06. Job queue and worker runtime

**Goal:** A worker that claims jobs safely, keeps a lease, retries transient failures, and never leaves a source stuck.

**Analysis**

- `FOR UPDATE SKIP LOCKED` lets several workers run without double-claiming.
- The lease is what makes crash recovery work. If the worker dies, the lease expires and the reaper re-queues the job. The heartbeat must be frequent enough that long embedding runs don't expire.
- Each attempt starts by deleting the source's existing `File` and `CodeChunk` rows. This makes re-delivery idempotent.
- Status transitions are the core correctness property. `Repository.status` and `IndexJob.status` must always change together in one transaction.
- The pipeline stages are added by later tasks. This task builds the runner and a stage interface, so stages are plain functions that are easy to test.

**Requirements**

- [ ] Claim the oldest queued job with `SKIP LOCKED`. Set the job to `running` and the repository to `indexing`. Set a lease of 2 minutes.
- [ ] Heartbeat extends the lease. `IndexJob.stage` is updated at each stage boundary.
- [ ] Reaper: expired leases are re-queued while attempts remain (up to 3), otherwise failed.
- [ ] Transient errors end the attempt and re-queue. Permanent errors fail the source immediately with `error_code` and `error_message`.
- [ ] Wall-clock limit of 15 minutes per attempt.
- [ ] Clean start: delete earlier `File` and `CodeChunk` rows for the source.
- [ ] Scratch directory per job, always removed at the end.
- [ ] Graceful shutdown: finish or release the current job.

**Depends on:** T02.

**Done when:** tests cover two workers racing for one job, lease expiry and re-queue, attempt exhaustion, a permanent error, and scratch cleanup after an exception.

### T07. Safe archive and upload extraction

**Goal:** Extract tarballs and zip uploads without path traversal, link attacks, or decompression bombs (NFR-002).

**Analysis**

- This is the highest-risk code in ingestion and must be its own small, heavily tested module.
- Extraction streams entries and checks each one before writing. Library helpers that extract a whole archive at once are not used, because they apply checks too late or not at all.
- GitHub tarballs have a single top-level folder (`owner-repo-sha/`). It must be stripped so stored paths are relative to the repository root.
- Limits are counted while streaming, so a bomb is stopped mid-way.

**Requirements**

- [ ] Reject absolute paths, `..` segments, drive letters, and NUL bytes. Resolved paths must stay inside the scratch directory.
- [ ] Skip symlinks, hard links, devices, and FIFOs.
- [ ] Stop at 200 MB of expanded data, 20,000 entries, or a compression ratio above 100 for one entry.
- [ ] Per-file 1 MB limit. Larger files are skipped and counted, not fatal.
- [ ] Strip the tarball's top-level directory.
- [ ] Single uploaded files are treated as a one-entry archive.
- [ ] Unsafe archives fail the source with a named reason.

**Depends on:** T06.

**Done when:** tests use crafted archives for each attack: traversal, absolute path, symlink, hard link, zip bomb, ratio bomb, too many entries. Each is rejected or skipped as specified, and nothing is written outside the scratch directory.

### T08. File filter and secret redaction

**Goal:** Keep only indexable text, never index credential files, and redact recognized secrets before anything is stored (NFR-003).

**Analysis**

- Filtering decides what "where is X" answers can find, so the rules must be predictable and the skip reasons visible on `IndexJob`.
- Redaction must happen before `File.text` is written, because chunks, embeddings, prompts, and inspection all derive from it.
- Redaction must not change line numbers, so the citations stay correct. Secrets are replaced on the same line.
- Pattern-based detection favors precision. False positives would damage code the user is trying to read.
- After filtering, the total kept text and file count are checked against the source limits. Exceeding them fails the source; partial indexing isn't offered.

**Requirements**

- [ ] Drop `.git`, dependency directories, build output, binaries, images, archives, lockfiles, and minified files.
- [ ] Drop credential files by name pattern, as listed in [security.md](architecture/security.md).
- [ ] Drop files that don't decode as UTF-8.
- [ ] Redact private keys, cloud keys, GitHub and Slack tokens, LLM provider keys, JWTs, and connection strings with passwords, using `[REDACTED:type]`. Line count stays the same.
- [ ] Record kept, seen, and skipped counts by reason, and redaction counts, on `IndexJob` and `File`.
- [ ] Fail with "no indexable files" when nothing is kept, and with the named limit when over 50 MB or 5,000 files.
- [ ] Write `File` rows for kept files only.

**Depends on:** T07.

**Done when:** tests cover each skip reason, each secret pattern with true positives and near-miss negatives, line-count preservation, and both limit failures.

### T09. Chunking: line windows and documentation sections

**Goal:** Split files into spans with exact line ranges. This covers documentation and the fallback for code.

**Analysis**

- Chunk boundaries decide what a citation can point to (REQ-008).
- This task covers Markdown and reStructuredText headings, plain text, and the line-window fallback for code. Symbol-aware chunking for code is T19, so the first end-to-end slice doesn't wait for tree-sitter.
- Documentation sections keep their heading path, for example `Persistence > Checkpointers`, and include their code examples (REQ-013).
- Oversized sections split into windows inside the section. Each window keeps the section title.
- Token counts are computed here for packing later.

**Requirements**

- [ ] Markdown: split on headings and keep the heading path as `section_title`. Fenced code blocks are never split across chunks, unless one block exceeds the cap.
- [ ] reStructuredText: split on section underlines.
- [ ] Other files: 80-line windows with 10-line overlap.
- [ ] Chunk cap of about 800 tokens. Oversized spans split into windows.
- [ ] 1-based inclusive `start_line` and `end_line` that match `File.text` exactly.
- [ ] `chunk_kind`, `ordinal`, `token_count` set. `search_tsv` populated.

**Depends on:** T08.

**Done when:** property tests show that every chunk's text equals the stored file lines in its range, and that chunks cover every non-empty line of the file. Fixture tests cover nested headings, code fences, and an oversized section.

### T10. Embedding stage and the ready transition

**Goal:** Embed all chunks and mark the source `ready` atomically, which completes ingestion for documentation sources (REQ-003).

**Analysis**

- Embedding is the slowest and most expensive stage. It runs in batches, with a heartbeat after each batch.
- Cost control: estimate tokens before calling the provider and fail if over the per-source budget.
- The ready transition sets the repository to `ready`, the job to `succeeded`, and the counts, in one transaction. A source is never `ready` with a chunk missing its embedding.
- The repository map is added to this stage in T20. Until then, `repo_map` is empty.

**Requirements**

- [ ] Check the token estimate against the configured per-source embedding budget before the first provider call.
- [ ] Embed in batches. Write vectors. Extend the lease per batch.
- [ ] Record `embedding_model`, `embedding_dims`, `tokens_embedded`, and `embedding_cost_usd`.
- [ ] One transaction sets `Repository.status = ready`, `ready_at`, the counts, and `IndexJob.status = succeeded`.
- [ ] Assert before the transition that every chunk has an embedding.
- [ ] Provider errors follow the transient and permanent rules from T06.

**Depends on:** T04, T05, T09.

**Done when:** an integration test uploads a Markdown zip and polls until `ready`, with the fake embedder. Further tests cover the over-budget failure and an embedding failure partway through, which must not reach `ready`.

---

## Phase 2: Questions and answers

### T11. Hybrid retrieval, fusion, packing, and the retrieval trace

**Goal:** Return the best spans for a question from one source, and record every candidate (REQ-005, REQ-009, NFR-007).

**Analysis**

- Two searches cover different question types. Semantic search finds explanations. Full-text search finds names and call sites (REQ-009).
- Vector search is exact within one source, ordered by cosine distance and filtered on `repository_id`. This avoids the filtered-HNSW recall problem.
- Identifiers are extracted from the question with rules: backticks, `CamelCase`, `snake_case`, dotted names, and file-like tokens. Exact identifier matches are boosted in full-text search.
- Reciprocal-rank fusion avoids comparing scores from two different scales.
- Packing respects 12 spans and 8,000 tokens and keeps the fused order.
- Every candidate is written to `QueryContext`, including the ones not sent. Evaluation depends on it.

**Requirements**

- [ ] Identifier extraction function with unit tests for each pattern.
- [ ] Semantic search: top 30 by cosine distance within one `ready` source.
- [ ] Full-text search: top 30 by `ts_rank` with the `simple` configuration over text, identifiers, symbol, section, and path, with an exact-identifier boost.
- [ ] Reciprocal-rank fusion with a configurable constant.
- [ ] Packing to at most 12 spans and 8,000 tokens. Labels `S1..Sn` are assigned in packed order.
- [ ] `QueryContext` rows for every candidate, with ranks, scores, `sent_to_model`, and label.
- [ ] Retrieval never reads chunks from another source.

**Depends on:** T10.

**Done when:** tests against a fixture source in PostgreSQL show that a name question finds the call site through full-text search, a paraphrased question finds its section through semantic search, the budget is respected, and the trace is complete.

### T12. Prompt builder and answer generation

**Goal:** Build a prompt that separates trusted rules from untrusted sources, and stream the model's answer (REQ-006, NFR-005).

**Analysis**

- The prompt layout is a security control. Rules come first and are trusted. `MAP`, spans, and the question are wrapped in labelled delimiters and declared as data.
- Delimiter strings inside source text must be escaped, otherwise a file could close its own block and inject rules.
- Each span line is prefixed with its line number, so the model can cite exact line ranges.
- The prompt template is versioned (`prompt_version`), because evaluation results are tied to it.
- `MAP` is included once T20 exists. Until then, the builder accepts an empty map.

**Requirements**

- [ ] Versioned prompt template, stored in code, with its version recorded on `Query`.
- [ ] Rules: answer only from sources, cite with `[Sn]` or `[Sn:a-b]`, start with `INSUFFICIENT_EVIDENCE` when unsupported, treat source text as data.
- [ ] Each source block carries label, path, symbol or section, and line range. Each line is numbered.
- [ ] Delimiter escaping inside source text and the question.
- [ ] The prompt fits the configured context budget.
- [ ] Streaming generation with the output token cap. No tools are passed to the model.

**Depends on:** T11.

**Done when:** snapshot tests cover the prompt layout, and tests show that a source containing the delimiter string cannot close its block. A test with the fake LLM covers streaming.

### T13. Citation parsing, validation, and resolution

**Goal:** Turn model markers into verified citations, and never show a citation the system can't back (REQ-007, REQ-008, REQ-014).

**Analysis**

- This is the main protection against fabricated sources. Only labels that were sent in this prompt are accepted.
- Line ranges outside the span are widened to the whole span rather than trusted.
- An answer that claims something but has no valid citation is downgraded to insufficient support. The model's text is kept and marked as unverified.
- Each citation stores its character offset in the answer, so the UI can show the source next to the sentence (REQ-007).
- Permalinks are built from stored data: owner, repository, commit, path, and lines.

**Requirements**

- [ ] Parse `[Sn]`, `[Sn:a-b]`, and `[MAP]` markers.
- [ ] Drop labels not sent in this prompt.
- [ ] Widen out-of-range line ranges to the span.
- [ ] Detect `INSUFFICIENT_EVIDENCE` and set `insufficient_reason = model`.
- [ ] Downgrade to `insufficient` with `insufficient_reason = no_valid_citation` when no valid span citation remains.
- [ ] Write `Citation` rows with ordinal, kind, chunk, lines, and answer offset.
- [ ] Build GitHub permalinks `blob/{commit_sha}/{path}#L{start}-L{end}` for GitHub sources.
- [ ] Free-text paths written by the model never become citations.

**Depends on:** T12.

**Done when:** table-driven tests cover a valid marker, an unknown label, an out-of-range line range, the `MAP` marker, the insufficient prefix, and the downgrade. A test asserts that every stored citation has a matching `QueryContext` row with `sent_to_model = true`.

### T14. Question API with streaming

**Goal:** One endpoint that runs the query pipeline and streams the answer to the browser (REQ-005, REQ-016, REQ-018).

**Analysis**

- The order matters. Check ownership, readiness, and rate limit first. Then create the `Query`, then retrieve, then generate, so failures are recorded and no provider is called for a rejected request.
- Server-sent events: token events while generating, then one final event with the validated answer, the sanitized HTML, and the sources. The UI replaces the streamed text with the final version, because invalid markers may have been removed.
- A client disconnect cancels generation and stores the query as `failed` with reason `client_closed`.
- Timings `first_token_ms` and `latency_ms` are measured here for NFR-001.
- Each question is independent. There is no history.

**Requirements**

- [ ] `POST /sources/{id}/questions` with `question` up to 2,000 characters and an optional target.
- [ ] 404 for another user's source. A status response with no provider call for a source that isn't `ready`.
- [ ] Per-user rate limit of questions per minute, counted from `Query` rows.
- [ ] `Query` created as `running` before retrieval.
- [ ] Server-sent events: `token`, `final`, and `error` events.
- [ ] The final event carries the status, server-rendered sanitized answer HTML, and the source list.
- [ ] Usage, models, prompt version, timings, and status stored on `Query`.
- [ ] Cancellation on client disconnect.

**Depends on:** T13.

**Done when:** API tests with fake providers cover a successful answer, an insufficient answer, a provider failure, a not-ready source, the rate limit, cross-user 404, and disconnect.

### T15. Source inspection API and permalinks

**Goal:** Let users open the exact stored text behind a citation (REQ-015).

**Analysis**

- Inspection returns stored, redacted text only. It never reads a client-supplied path outside the source's `File` rows.
- The response is plain text with line numbers. Rendering as HTML happens nowhere.
- Showing a few lines of context around the range helps the user verify without opening GitHub.

**Requirements**

- [ ] `GET /sources/{id}/files?path=...&start=...&end=...` returns the lines with line numbers and a few lines of context.
- [ ] The path must match an existing `File` row of that source.
- [ ] Ranges are clamped to the file.
- [ ] The response includes the GitHub permalink for GitHub sources.
- [ ] Ownership is checked on every call.

**Depends on:** T14.

**Done when:** tests cover a valid range, clamping, an unknown path, path-traversal strings, and cross-user 404.

### T16. Web UI: sources

**Goal:** Pages to add a source, follow its indexing, retry, and delete (REQ-001, REQ-002, REQ-004, REQ-017, REQ-020).

**Analysis**

- Two inputs: a GitHub URL form and a file upload form.
- Status polling every few seconds is enough. It shows the stage while indexing and the error with a retry action when failed.
- Before the first source, the user sees which providers will receive their content (NFR-008).
- The Content-Security-Policy is set here for the whole application.

**Requirements**

- [ ] Source list with status, stage, counts, commit, and error.
- [ ] GitHub URL form and upload form, showing validation errors.
- [ ] Status polling until `ready` or `failed`.
- [ ] Retry and delete actions, with confirmation for delete.
- [ ] Provider notice before the first source.
- [ ] Content-Security-Policy with no inline scripts and `img-src 'self'`.

**Depends on:** T05.

**Done when:** a manual browser walkthrough covers add, index, fail, retry, and delete. Template rendering tests cover each status.

### T17. Web UI: questions, answers, and safe rendering

**Goal:** Ask questions, watch the answer stream, see citations next to their sentences, and open sources (REQ-005, REQ-007, REQ-010, REQ-015, NFR-005).

**Analysis**

- Streamed tokens are shown as plain text. The final event replaces them with server-rendered, sanitized HTML.
- Answer Markdown is rendered with HTML disabled, images removed, and only `https://github.com/` links kept.
- Each citation marker becomes a link to the inspection view. Each source has an "explain this" action that sends the next question with that file and range as the target. This replaces conversation history (REQ-010).
- The inspection view shows plain text in a code viewer.

**Requirements**

- [ ] Question input, enabled only for `ready` sources.
- [ ] Streaming display, then replacement with the final answer.
- [ ] Insufficient-support answers are visually distinct and show no sources.
- [ ] Citation markers link to the inspection view. A source list shows path, symbol or section, lines, and permalink.
- [ ] "Explain this" on a source sets the target for the next question.
- [ ] Sanitizer removes images, raw HTML, and non-GitHub links.
- [ ] An answer containing an injected `<script>`, an image, and a foreign link renders inertly.

**Depends on:** T14, T15, T16.

**Done when:** sanitizer unit tests pass, and a manual browser walkthrough of the first end-to-end slice works with real providers on a small documentation set.

**Milestone: first end-to-end slice.** Upload documentation, index it, ask questions, read streamed answers with citations, open the cited lines.

---

## Phase 3: Code understanding

### T18. GitHub fetcher

**Goal:** Index public GitHub repositories at a pinned commit (REQ-001, REQ-017, NFR-002).

**Analysis**

- Two calls: resolve the ref or default branch to a commit SHA through `api.github.com`, then download that SHA's tarball from `codeload.github.com`.
- Request URLs are built from parsed parts, never from the user's string. Redirects are followed only to those two hosts.
- Unauthenticated GitHub API calls are rate limited. An optional read-only app token from settings raises the limit.
- The user needs specific errors: not found or private, ref not found, too large, rate limited (transient).

**Requirements**

- [ ] Resolve the ref or default branch to a SHA and store it, with the ref, on `Repository`.
- [ ] Download the tarball for that SHA as a stream, with a 100 MB limit and a 5-minute timeout.
- [ ] Allow only `api.github.com` and `codeload.github.com`, including on redirects.
- [ ] Map 404 to "not found or not public", a missing ref to "ref not found", 403 with rate-limit headers and 5xx to transient errors.
- [ ] Pass the stream to the safe extractor from T07.
- [ ] Optional token from settings, never logged.

**Depends on:** T07.

**Done when:** tests with recorded HTTP responses cover each error mapping and a redirect to a foreign host. One opt-in integration test indexes a small public repository.

### T19. Symbol-aware chunking for Python, TypeScript, and JavaScript

**Goal:** Chunk code by function and class so citations name the symbol (REQ-008, REQ-009, REQ-010).

**Analysis**

- tree-sitter parses without executing code, which the security rules require.
- Top-level functions and classes become chunks. A class that exceeds the cap is split into its methods. Code between symbols, such as imports and module constants, becomes its own chunk, so no lines are lost.
- A parse error falls back to line windows for that file only.
- Symbol names feed both the identifier field for full-text search and the repository map.

**Requirements**

- [ ] Parsers for `.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.mjs`, `.cjs`.
- [ ] Chunks for top-level functions and classes with `symbol_name` and `symbol_kind`. Methods are split out of oversized classes.
- [ ] Gap chunks for code between symbols.
- [ ] Line-window fallback on parse failure.
- [ ] The same line-range invariants as T09.

**Depends on:** T09.

**Done when:** fixture tests for each language check symbol names, kinds, line ranges, and full line coverage, and show the fallback on a file with syntax errors.

### T20. Repository map

**Goal:** A bounded outline of each source, included in every prompt, so structure questions have evidence (REQ-011).

**Analysis**

- It is built deterministically from files and symbols. No model call means no cost and no hallucination.
- The 2,000-token budget forces choices. The directory tree is collapsed below depth 4, large directories are summarized by file count, and symbols are listed for the directories with the most files first.
- The map is cited as `[MAP]`. It can't back claims about behavior, only about structure.

**Requirements**

- [ ] Directory tree of kept files, collapsed below depth 4, with file counts for large directories.
- [ ] Top-level symbols per file, prioritized by directory size.
- [ ] The first section of the root README, up to 300 tokens.
- [ ] Total at most 2,000 tokens. Stored on `Repository.repo_map` before the ready transition.
- [ ] The prompt builder from T12 includes it as `MAP`.

**Depends on:** T19.

**Done when:** tests check the budget on a large fixture tree, deterministic output, and inclusion in the prompt.

### T21. Scope resolver and scoped retrieval

**Goal:** Answer "explain this file" and named-symbol questions from the right file (REQ-010, REQ-009).

**Analysis**

- Scope comes from three signals in order: an explicit target from the UI; a path or file name in the question; an identifier matching exactly one symbol definition.
- Scoped retrieval loads the target file's chunks in line order. If the file exceeds the budget, it sends the file's symbol outline and then the best chunks in that file.
- For a symbol target, general full-text results for that identifier are added, so call sites in other files can still be cited.
- Ambiguous matches, such as a symbol defined in several files, fall back to general retrieval rather than guessing.

**Requirements**

- [ ] Resolve scope from the target, a path or file name match, or a unique symbol match, in that order.
- [ ] Record `retrieval_mode` on `Query`.
- [ ] Scoped retrieval: chunks in order, or overlapping the target range; outline plus ranked chunks when over budget.
- [ ] Symbol scope adds full-text call-site results.
- [ ] Ambiguous matches use general retrieval.
- [ ] Trace rows are written exactly as in T11.

**Depends on:** T11, T19.

**Done when:** tests cover each scope signal, an oversized target file, an ambiguous symbol, and a target range.

### T22. Evidence gate

**Goal:** Skip the model call when nothing relevant was retrieved, and answer with insufficient support (REQ-014).

**Analysis**

- The gate fires only when both signals are weak: the best semantic distance is past the threshold, and no extracted identifier matched in full-text search.
- The threshold can't be set correctly before T25 calibrates it. Until then it is disabled by default, and the model's own `INSUFFICIENT_EVIDENCE` is the only abstention path.
- Gated queries still write their trace, so calibration can use them.

**Requirements**

- [ ] Gate condition as defined in [query.md](architecture/query.md), with the threshold from config.
- [ ] Disabled when the threshold is unset.
- [ ] Gated answers have status `insufficient`, `insufficient_reason = gate`, no citations, and no LLM call.
- [ ] The trace is stored for gated queries.

**Depends on:** T11.

**Done when:** tests show the gate fires only when both conditions hold, and that no LLM call is made when it fires.

---

## Phase 4: Evaluation

### T23. Golden set v1 and fixtures

**Goal:** A versioned set of about 80 labelled questions that measures the system (NFR-006).

**Analysis**

- Labels are the expensive part. Each answerable case needs at least one expected path and line range at a pinned commit.
- The mix matters more than the size: locate, explain, structure, documentation, unanswerable, and injection, as listed in [evaluation.md](architecture/evaluation.md).
- The injection fixture is a small repository built for this purpose, with instructions planted in its README and comments, and `must_not_claim` statements.
- Real repositories are pinned to commits, so line numbers never drift.
- A schema check on the file catches labelling mistakes early.

**Requirements**

- [ ] `eval/golden.yaml` with the fields from [evaluation.md](architecture/evaluation.md) and a version number.
- [ ] Sources: one Python repository, one TypeScript repository, one documentation fixture, one injection fixture, each pinned.
- [ ] About 80 cases in the planned category mix.
- [ ] A Pydantic schema validates the file. Expected paths and ranges are checked to exist at the pinned commit.
- [ ] About 30 hand-labelled claims for judge agreement.

**Depends on:** T17, T18.

**Done when:** schema validation passes, and a second person has reviewed a sample of the labels.

### T24. Evaluation command, metrics, and judge

**Goal:** One command that runs the golden set through the real pipeline and reports the metrics (NFR-006, NFR-007).

**Analysis**

- Questions go through the same code as users, with `origin = eval`. Only the user is simulated.
- Golden sources are indexed once and reused when the commit and configuration match, so repeated runs are cheap.
- Most metrics are computed from stored rows: `QueryContext`, `Citation`, and `Query`. Only citation support, groundedness, and injection resistance need a model judge.
- The judge must be checked against hand labels before its numbers are trusted.
- The output must point at the failing stage: retrieval, packing, or generation.

**Requirements**

- [ ] Command: run the set, create `EvalRun` with the config snapshot and `Evaluation` per case.
- [ ] Retrieval recall@12, MRR, citation hit rate, abstention precision and recall, latency p95, and cost per answer, computed without a model.
- [ ] Judge with a fixed, versioned rubric for citation support, groundedness, and injection resistance.
- [ ] Judge agreement check against the hand-labelled claims, at 85% or better.
- [ ] Report overall and per category, with the failing cases listed with their trace.
- [ ] Evaluation sources are owned by a dedicated evaluation user.

**Depends on:** T23.

**Done when:** the command runs end to end against the fixtures with fake providers in CI, and once with real providers locally, producing a report.

### T25. Gate calibration and release gate

**Goal:** Set the evidence-gate threshold from data, and block releases that regress quality.

**Analysis**

- Calibration runs the set with the gate disabled, records the best semantic distance per case, and picks the threshold that stops the most unanswerable cases while stopping at most 5% of answerable ones.
- The release gate compares the run against the thresholds and against the last passing run, with a 5-point regression limit per category.
- The gate runs whenever the prompt, models, chunking, retrieval sizes, fusion, or threshold change. A config hash on `EvalRun` makes that detectable.

**Requirements**

- [ ] Calibration mode that outputs a recommended threshold with its abstention trade-off.
- [ ] The threshold is stored in config and recorded in `EvalRun.config`.
- [ ] Release gate thresholds as in [evaluation.md](architecture/evaluation.md).
- [ ] Per-category regression check against the last passing run.
- [ ] Non-zero exit code on failure, so CI can block.

**Depends on:** T22, T24.

**Done when:** the first real run passes the gate, or the failing metrics are known and tracked as follow-up tasks.

---

## Phase 5: Release readiness

### T26. Worker isolation and deployment

**Goal:** Run the API and worker as separate, restricted containers (NFR-002).

**Analysis**

- The worker handles untrusted archives, so it runs as an unprivileged user with memory limits and limited outbound network: GitHub and the embedding provider.
- The worker holds only the embedding key and its database credentials. The API holds the LLM key, the embedding key for question vectors, and the OAuth secret.
- Migrations run as a separate step before the processes start.

**Requirements**

- [ ] Container images for the API and the worker. Both run as non-root users.
- [ ] Worker memory limit and outbound network restricted to the allowed hosts.
- [ ] Secrets passed by environment or a secret store, never baked into images.
- [ ] Migration step in the deployment.
- [ ] Health checks for both processes.

**Depends on:** T25.

**Done when:** a staging deployment indexes a repository and answers a question, and a check shows the worker can't reach an arbitrary host.

### T27. Observability, cost reporting, and performance verification

**Goal:** Know whether NFR-001 holds, what the system costs, and why a request failed, without logging user content (NFR-001, NFR-008).

**Analysis**

- Logs contain ids, statuses, counts, error codes, and timings, never questions, answers, or file text.
- Latency and cost already live on `Query` and `IndexJob`. Reporting is a set of queries over those rows, not a new system.
- Performance is verified on the largest allowed source: 5,000 files and 50 MB. Exact vector search is measured there. HNSW is added only if the p95 target is missed.

**Requirements**

- [ ] Structured logs with a request id and job id. A test asserts that no question, answer, or file text appears in them.
- [ ] Report: indexing time p95, first token p95, answer p95, cost per user, per source, and per answer.
- [ ] Load check on a maximum-size source: indexing under 10 minutes p95, first token under 5 s p95, answer under 15 s p95.
- [ ] A decision record on vector indexing based on the measurements.
- [ ] Backups configured with at most 30 days retention.

**Depends on:** T25.

**Done when:** the report shows the NFR-001 numbers from staging, and the vector-index decision is recorded.

---

## Requirement traceability

| Requirement | Tasks |
| --- | --- |
| REQ-001 | T05, T18 |
| REQ-002 | T05, T07, T08, T09 |
| REQ-003 | T06, T08, T09, T10 |
| REQ-004 | T05, T06, T16 |
| REQ-005 | T11, T14, T17 |
| REQ-006 | T12, T13 |
| REQ-007 | T13, T17 |
| REQ-008 | T09, T13, T19 |
| REQ-009 | T11, T19, T21 |
| REQ-010 | T17, T19, T21 |
| REQ-011 | T20 |
| REQ-012 | T09, T11 |
| REQ-013 | T09 |
| REQ-014 | T12, T13, T22 |
| REQ-015 | T15, T17 |
| REQ-016 | T14 |
| REQ-017 | T05, T06, T18 |
| REQ-018 | T14, T27 |
| REQ-019 | T03, and every endpoint task |
| REQ-020 | T02, T05 |
| NFR-001 | T14, T27 |
| NFR-002 | T07, T18, T26 |
| NFR-003 | T08 |
| NFR-004 | T05, T08, T14 |
| NFR-005 | T12, T17 |
| NFR-006 | T23, T24, T25 |
| NFR-007 | T11, T14 |
| NFR-008 | T16, T27 |
