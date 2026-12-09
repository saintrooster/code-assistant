# Ingestion Pipeline

Ingestion turns a GitHub repository or an uploaded documentation set into a `ready` source: stored files, chunks with embeddings and full-text index, and a repository map. Until the source is `ready`, it can't be queried.

The pipeline runs in the worker process. The API only validates input, inserts `Repository` and `IndexJob`, and returns `pending`.

## Input

| Input | Accepted |
| --- | --- |
| GitHub repository | `https://github.com/{owner}/{repo}`, optionally with `/tree/{ref}`. Public repositories only. |
| Documentation upload | `.md`, `.markdown`, `.rst`, `.txt` files, or one `.zip` containing them. |
| Rejected before a job starts | Other hosts, other URL shapes, empty uploads, other extensions, uploads over the compressed limit, a user over the daily source quota. |

Code is indexed only through a GitHub repository. Documentation inside a repository, such as `README.md` and `docs/`, is indexed by the repository path. PDF, HTML, and documentation-site URLs are out of MVP scope.

## Job execution

The queue is the `index_job` table. There is no separate broker.

| Rule | Behavior |
| --- | --- |
| Claim | The worker selects the oldest `queued` job with `FOR UPDATE SKIP LOCKED`, sets it to `running`, and takes a 2-minute lease. |
| Heartbeat | The worker extends the lease after each stage and each embedding batch. |
| One active job per source | A partial unique index on `repository_id` where the job is `queued` or `running`. |
| Clean start | Each attempt first deletes any `File` and `CodeChunk` rows already stored for that source, so a re-delivered job is idempotent. |
| Reaper | An expired lease fails that attempt. If attempts remain, the source returns to `pending` and a new `IndexJob` is queued; otherwise the source fails. |
| Transient errors | GitHub 5xx, provider 429 or 5xx, and timeouts are retried with exponential backoff inside a stage. If those retries run out, that attempt is marked `failed`. While fewer than 3 attempts have been used, the source returns to `pending` and a new `IndexJob` is queued. |
| Permanent errors | Not found, private, over a limit, nothing indexable. These fail the source immediately. |
| Wall-clock timeout | 12 hours per attempt. |

## Stages

```mermaid
flowchart TD
  claim[Claim IndexJob, Repository indexing]
  fetch[Fetch: resolve commit, download tarball, or read upload]
  extract[Stream-extract with path, link, size checks]
  filter[Filter paths, extensions, size, credential files]
  redact[Redact recognized secrets]
  storeFiles[Write File rows]
  parse[Parse symbols and headings]
  chunk[Write CodeChunk rows with full-text index]
  embed[Embed chunks in batches]
  map[Build repository map]
  ready[Repository ready, IndexJob succeeded]
  fail[Repository failed with error]
  retry[IndexJob re-queued]

  claim --> fetch --> extract --> filter --> redact --> storeFiles --> parse --> chunk --> embed --> map --> ready
  fetch -->|"permanent error"| fail
  extract -->|"limit exceeded or unsafe archive"| fail
  filter -->|"nothing indexable"| fail
  embed -->|"transient error, attempts left"| retry
  embed -->|"attempts exhausted"| fail
```

| Stage | Work | Writes |
| --- | --- | --- |
| Fetch | For GitHub: resolve the requested ref or default branch to a commit SHA, then download that commit's tarball. For uploads: read the stored bytes. | `Repository.commit_sha` |
| Extract | Stream entries into memory; nothing is written to disk. Enforce the rules in [security.md](security.md). | Nothing persistent |
| Filter | Drop paths and files that are not useful or are unsafe to index. | Skip counts on `IndexJob` |
| Redact | Replace recognized secrets with a placeholder. | Redaction count on `IndexJob` and `File` |
| Store files | Persist decoded text of kept files only. | `File` |
| Parse | Find symbols in supported languages and headings in documentation. | Kept for chunking |
| Chunk | Split each file into spans. The database maintains a `tsvector` over chunk text, symbol name, section title, and path. | `CodeChunk` |
| Describe | The answer model writes one or two plain-English sentences per code chunk outside tests, eight chunks per call. A failed call leaves those chunks without a description; indexing goes on. Off with `INDEX_DESCRIPTIONS=false`, and skipped when no answer-model key is set. | `CodeChunk.description` |
| Embed | Batch chunk text, and each description, through the source's embedding model. | `CodeChunk.embedding`, `CodeChunk.description_embedding` |
| Map | Build the repository outline. | `Repository.repo_map` |
| Ready | Set the source to `ready` and the job to `succeeded` in one transaction. | `Repository`, `IndexJob` |

`IndexJob.stage` is updated at each stage boundary so the status API can show progress.

## What is indexed

Kept:

- source files with a known text extension;
- Markdown, reStructuredText, and plain-text documentation.

Dropped:

- `.git`, dependency directories such as `node_modules` and `vendor`, and build output such as `dist`, `build`, and `target`;
- binaries, images, archives, lockfiles, minified files, and files that do not decode as UTF-8;
- credential files: `.env` and `.env.*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `credentials*.json`, `.npmrc`, `.pypirc`, `.netrc`, `.git-credentials`;
- files over 1 GB.

If filtering leaves nothing, the source fails with "no indexable files." If the kept text exceeds 1 GB or 100,000 files, the source fails with the limit named. A file that is skipped (binary, unknown type, too large, not UTF-8) does not fail the source. Partial indexing of files that would have been kept is not offered, because silently missing files would make "where is X" answers wrong.

## Chunk boundaries

The span determines what a citation can point at.

| Material | Span | Fallback | Metadata kept |
| --- | --- | --- | --- |
| Python, TypeScript, JavaScript | One top-level function or class. Methods split out when a class exceeds the size cap. | 80-line windows with 10-line overlap | Path, language, symbol name, symbol kind, start and end line |
| Other code | 80-line windows with 10-line overlap | — | Path, language, start and end line |
| Markdown, reStructuredText | One heading section, including its code examples | 80-line windows inside an oversized section | Path, section title, start and end line |
| Plain text | 80-line windows | — | Path, start and end line |

Symbol extraction uses tree-sitter grammars for the three listed languages only. Supporting another language means adding a grammar; the fallback still gives file and line citations.

Chunk size is capped at about 800 tokens. Token counts use one shared estimate, `count_tokens`: one token per four characters, rounded up. The prompt budget in answer generation uses the same function. Line numbers are 1-based and refer to the stored `File.text`, which is the redacted text.

## Repository map

The map gives the model evidence for structure and architecture questions (REQ-011), which top-k chunk search cannot answer.

It is built deterministically from data the worker already has. No model is called.

1. The directory tree of kept files, collapsed below depth 4 and summarized as file counts for large directories. A directory with more than 20 kept files is shown as a count, and so is anything nested deeper than 4 levels.
2. For each file with symbols, its top-level symbol names, starting with the largest top-level directories by number of kept files.
3. The first section of the root README, up to 300 tokens.

The map is truncated to 2,000 tokens. Symbols are shortened first, then the directory tree. The README opening stays unless it alone exceeds the budget. The map is stored once per source and included in every prompt as source label `MAP`.

## Sequence

```mermaid
sequenceDiagram
  participant API
  participant DB as PostgreSQL
  participant Worker
  participant GitHub
  participant Embeddings

  API->>DB: Insert Repository pending and IndexJob queued
  Worker->>DB: Claim job, take lease
  Worker->>DB: Repository indexing, stage fetch
  alt GitHub source
    Worker->>GitHub: Resolve ref to commit SHA
    Worker->>GitHub: Download tarball for SHA
    GitHub-->>Worker: Archive stream or error
  else Documentation upload
    Worker->>DB: Read uploaded bytes
  end
  Worker->>Worker: Extract, filter, redact
  Worker->>DB: Delete rows from earlier attempt
  Worker->>DB: Insert File rows
  Worker->>Worker: Parse and chunk
  Worker->>DB: Insert CodeChunk rows
  loop Batches
    Worker->>Embeddings: Embed chunk texts
    Embeddings-->>Worker: Vectors
    Worker->>DB: Update embeddings, extend lease
  end
  Worker->>DB: Write repo_map
  Worker->>DB: Repository ready and IndexJob succeeded
```

The worker reports nothing to the API directly. The UI polls the status API, which reads these rows.

## Status shown to the user

| `Repository.status` | UI state | Questions |
| --- | --- | --- |
| `pending` | Queued | Rejected |
| `indexing` | Processing, with `IndexJob.stage` | Rejected |
| `ready` | Complete, with file count, chunk count, and commit | Allowed |
| `failed` | Failed, with `error_message` and a retry action | Rejected |

## Failure behavior

| Failure | Result |
| --- | --- |
| Bad URL shape, other host, unsupported upload | Request rejected. No source is created. |
| Repository not found or private | Source `failed`: "repository not found or not public." |
| Archive unsafe or over a limit | Source `failed`, naming the rule or limit. |
| Provider outage | Retried within the attempt, then up to 3 attempts. After that the source is `failed`. |
| Worker crash | Lease expires. The reaper fails that attempt and, if attempts remain, queues a new one. The next attempt starts by deleting stored files and chunks. |
| User retries a failed source | New `IndexJob` with the next attempt number. Earlier rows are deleted when it starts. |

## Exit condition

Ingestion is done when `Repository.status` is `ready`. At that point every kept file has a `File` row, every chunk has an embedding, and `repo_map` is set. The query pipeline reads only `ready` sources.
