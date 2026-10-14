# System Architecture

The MVP is one workflow: provide a source, index it, ask a question, receive a grounded answer, and inspect the cited source.

This document describes the system that implements that workflow.

| Document | Scope |
| --- | --- |
| [ingestion.md](ingestion.md) | Fetching, filtering, chunking, embedding, and the repository map |
| [query.md](query.md) | Retrieval, generation, citations, streaming |
| [data-model.md](data-model.md) | Records and when each is created |
| [security.md](security.md) | Trust boundaries, fetch sandbox, secrets, access control, limits |
| [evaluation.md](evaluation.md) | Golden set, metrics, release gate |

No application code is specified here.

## Architectural style

A modular monolith with two processes and one database.

| Process | Contains |
| --- | --- |
| API process | Web UI assets, application API, query pipeline, source inspection |
| Worker process | Ingestion pipeline, job reaper |

| Store | Contains |
| --- | --- |
| PostgreSQL with pgvector | Users, sources, index jobs, files, chunks with embeddings and full-text index, queries, retrieval traces, citations, evaluation results |

The query pipeline is a module inside the API process, not a separate service. The job queue is a PostgreSQL table, not a separate broker. Microservices, a message broker, and a dedicated vector database are not justified at the MVP's size limits.

Evaluation is an offline command run against the same code, not a running component. See [evaluation.md](evaluation.md).

## Context

```mermaid
flowchart LR
  developer[Developer]
  app[AI Developer Assistant]
  github[GitHub]
  embed[Embedding provider]
  llm[LLM provider]

  developer -->|"URL, documents, questions"| app
  app -->|"streamed answer and source locations"| developer
  app -->|"read repository tarball"| github
  app -->|"embed text"| embed
  app -->|"generate answer"| llm
```

The assistant does not edit code, open pull requests, or act as an IDE. It reads one defined source and answers from that source. Indexed content and questions leave the system only to the configured embedding and LLM providers.

## Containers

```mermaid
flowchart TB
  developer[Developer]

  subgraph apiProcess [API process]
    ui[Web UI]
    api[Application API]
    query[Query pipeline]
    inspect[Source inspection]
  end

  subgraph workerProcess [Worker process]
    worker[Ingestion pipeline]
    reaper[Job reaper]
  end

  db[("PostgreSQL + pgvector")]
  github[GitHub]
  embed[Embedding provider]
  llm[LLM provider]

  developer --> ui
  ui --> api
  api --> query
  api --> inspect
  api -->|"insert index_job"| db
  query --> db
  query --> embed
  query --> llm
  inspect --> db
  worker -->|"claim job, write results"| db
  worker --> github
  worker --> embed
  reaper --> db
```

The API and the worker never call each other. The API inserts an `IndexJob` row. The worker claims it from the database, and the UI reads progress from the database through the API.

## Components

```mermaid
flowchart TB
  subgraph api [Application API]
    auth[Auth and ownership check]
    limits[Rate and quota limits]
    sources[Source API]
    status[Status API]
    ask[Question API, streaming]
    inspectApi[Source inspection API]
    del[Delete API]
  end

  subgraph ingestion [Ingestion pipeline]
    fetch[Sandboxed fetcher]
    filter[File and secret filter]
    parse[Parser]
    chunk[Chunker]
    embedder[Embedder]
    mapper[Repository map builder]
    finish[Mark ready]
  end

  subgraph querypipe [Query pipeline]
    scope[Scope resolver]
    retrieve[Hybrid retriever]
    gate[Evidence gate]
    generate[Answer generator]
    cite[Citation validator]
  end

  db[("PostgreSQL + pgvector")]

  auth --> limits
  limits --> sources
  limits --> ask
  auth --> status
  auth --> inspectApi
  auth --> del

  sources -->|"IndexJob"| db
  db -->|"claimed job"| fetch
  fetch --> filter --> parse --> chunk --> embedder --> finish
  parse --> mapper --> finish
  finish --> db

  ask --> scope --> retrieve --> gate --> generate --> cite
  retrieve --> db
  cite --> db
  inspectApi --> db
  status --> db
  del --> db
```

| Component | Role |
| --- | --- |
| Auth and ownership check | Authenticate the user. Scope every read and write to `owner_id`. Another user's source behaves as not found. |
| Rate and quota limits | Sources per day and questions per minute per user. Over-limit requests fail before any provider call. |
| Source API | Accept a GitHub URL or a documentation upload. Validate format and host. Insert `Repository` and the first `IndexJob`. |
| Status API | Expose `pending`, `indexing`, `ready`, or `failed`, plus the current stage and error. |
| Delete API | Delete a source and everything under it. |
| Sandboxed fetcher | Download a GitHub tarball at a resolved commit, or read an upload. Enforce the extraction rules in [security.md](security.md). |
| File and secret filter | Keep indexable text files. Drop credential files. Redact recognized secrets. Runs before anything is stored. |
| Parser | Extract symbols for Python, TypeScript, and JavaScript, and headings for Markdown and reStructuredText. Other languages get no symbols. |
| Chunker | Split files into symbol, section, or line-window spans with path and line range. |
| Embedder | Batch chunk text through one embedding model, with retry and backoff. |
| Repository map builder | Build a bounded text outline of the source: the directory tree, the top-level symbols per file, and the README opening. |
| Mark ready | Set the source to `ready` only after all files, chunks, embeddings, and the map are written. |
| Scope resolver | Decide whether a question targets a specific file or range, or the whole source. |
| Hybrid retriever | Combine vector search with full-text search over chunk text, symbols, and paths. |
| Evidence gate | Return an insufficient-support answer without a model call when retrieval finds nothing above a calibrated threshold. |
| Answer generator | Stream an answer that uses only the supplied spans and marks each claim with a span label. |
| Citation validator | Keep only labels that were sent to the model, with line ranges inside the cited span. Downgrade to insufficient support if no valid citation remains. |
| Source inspection API | Return stored file text for a cited range, as plain text. |

## Source states

`Repository.status` describes whether the source can be queried. Attempt details live on `IndexJob`.

```mermaid
stateDiagram-v2
  [*] --> pending: source accepted
  pending --> indexing: worker claims job
  indexing --> ready: all rows written
  indexing --> pending: transient error, attempts left
  indexing --> failed: permanent error or attempts exhausted
  failed --> pending: user retries
  ready --> [*]: user deletes
  failed --> [*]: user deletes
```

A source accepts questions only in `ready`, and `ready` is final in the MVP. Retrying a failed source first deletes the partial rows from the earlier attempt.

To index a newer commit, the user adds the repository again. That creates a new source with its own commit. The old one stays as it was until the user deletes it. Each source is pinned to one commit, so its citations never drift.

## Runtime paths

```mermaid
sequenceDiagram
  actor User
  participant UI
  participant API
  participant DB as PostgreSQL
  participant Worker

  User->>UI: Submit GitHub URL or documents
  UI->>API: Create source
  API->>DB: Insert Repository pending and IndexJob queued
  API-->>UI: pending
  Worker->>DB: Claim job with SKIP LOCKED
  Worker->>DB: Write files, chunks, embeddings, map
  Worker->>DB: Repository ready
  loop Until ready or failed
    UI->>API: Get status
    API->>DB: Read Repository and IndexJob
    API-->>UI: Status and stage
  end
  User->>UI: Ask a question
  UI->>API: Question, optional target
  API-->>UI: Streamed answer
  API-->>UI: Final answer with validated citations
  User->>UI: Open a citation
  UI->>API: Read stored range
  API-->>UI: Plain text and GitHub permalink
```

Indexing is asynchronous because repository size and embedding cost don't fit an interactive request. Questions stream over server-sent events, so the first token arrives while the rest is still being generated.

## External dependencies

| Dependency | Use | Failure visible to the user |
| --- | --- | --- |
| GitHub | Resolve the default branch to a commit and download that commit's tarball. | Invalid, private, missing, or over-limit repositories fail the source with a specific error. |
| Embedding provider | Vectors for chunks and for the question. | Transient errors are retried. Exhausted retries fail the source or the question. |
| LLM provider | Answer text. Offline evaluation also uses it as a judge. | The question fails with an error. No citation is stored. |

Public repositories only. A private repository is reported as inaccessible.

## Design choices

1. **One source per question, pinned to one commit.** Questions name a source. Citations link to that commit, so line numbers stay correct.
2. **No partial index is ever visible.** A source moves to `ready` only after every row is written. Retrieval reads only `ready` sources. There are no generations or blue/green swaps, because the MVP has no in-place re-index.
3. **Citations are validated, not trusted.** The model may only cite span labels it was given, and line ranges must fall inside that span. The displayed path, symbol, and lines come from stored rows.
4. **Structure questions use a repository map.** Every prompt includes a bounded outline of the source, so "how is this project structured" has evidence that top-k chunk retrieval would not provide.
5. **Targeted questions use scoped retrieval.** "Explain this file" loads that file's chunks in order, rather than searching the whole source by similarity.
6. **Indexed content is untrusted.** It is delimited as data in the prompt, the model has no tools, and output is rendered without HTML or remote images. See [security.md](security.md).
7. **One chat per repository.** A question from a person includes the recent turns of that repository's conversation, so a follow-up can refer to what was just asked. Answers still have to cite retrieved spans. "Explain this" on a citation still sends that file as the target. Evaluation questions are asked alone.
8. **Quality is measured offline before release.** A versioned golden set and retrieval traces on every query replace a live scoring service. See [evaluation.md](evaluation.md).

## Limits

| Limit | Value |
| --- | --- |
| Compressed download or upload | 1 GB |
| Indexed text per source | 1 GB |
| Embedding tokens per source | 300,000,000 (`embedding_budget_tokens`). Checked after chunking, before the first embedding call. Over budget fails the source with `embedding_budget_exceeded` and the estimate. |
| Single file | 1 GB |
| Files per source | 100,000 |
| Repository map in a prompt | 2,000 tokens |
| Retrieved context in a prompt | 12 spans, 8,000 tokens |
| Chat history in a prompt | 8 turns, 2,000 tokens, for questions from a person |
| Answer length | 1,500 output tokens |
| Sources per user per day | 10 |
| Questions per user per minute | 10 |

Limits are configuration values. Exceeding an ingestion limit fails the source with an error that names the limit. The performance targets are NFR-001 in [02-requirements.md](02-requirements.md).

## Requirement coverage

| Requirement | Where it is satisfied |
| --- | --- |
| REQ-001, REQ-002, REQ-017 | Source API, sandboxed fetcher, `failed` state with error |
| REQ-003, REQ-004 | Worker, mark ready, status API |
| REQ-005, REQ-016 | Question API |
| REQ-006, REQ-014 | Evidence gate, generation contract, citation validator |
| REQ-007, REQ-008, REQ-015 | Citation validator, stored file text, commit permalinks |
| REQ-009 | Full-text search over chunk bodies plus symbol and path matching |
| REQ-010 | Scope resolver and citation-as-target |
| REQ-011 | Repository map in every prompt |
| REQ-012, REQ-013 | Hybrid retrieval over documentation and code chunks |
| REQ-018, NFR-001 | Streaming answers, limits, golden-set latency measurement |
| REQ-019, REQ-020, NFR-002 to NFR-005, NFR-008 | [security.md](security.md) |
| NFR-006, NFR-007 | [evaluation.md](evaluation.md), retrieval trace on `Query` |
