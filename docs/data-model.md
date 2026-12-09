# Data Model

All records live in one PostgreSQL database with pgvector. Every record below `User` belongs to exactly one user, either directly or through its `Repository`, and is deleted with it.

A documentation upload uses the same records as a GitHub repository. `Repository.source_kind` is `github` or `documentation`. The upload's bytes live in `SourceUpload`, one row per documentation source. A GitHub source has no upload row; its files are fetched during indexing.

## When each record appears

```mermaid
flowchart LR
  signup[User signs in] --> User
  submit[Source accepted] --> Repository
  submit --> IndexJob
  IndexJob --> filtered[Files filtered and redacted] --> File
  File --> split[Files split] --> CodeChunk
  CodeChunk --> vectors[Chunks embedded] --> Embedding["Embedding (column on CodeChunk)"]
  Embedding --> ready[Repository ready]
  ready --> ask[Question submitted] --> Query
  Query --> retrieved[Retrieval done] --> QueryContext
  QueryContext --> validated[Citations validated] --> Citation
  evalcmd[Offline eval command] --> EvalRun
  EvalRun --> Evaluation
  Query -.->|"origin = eval"| Evaluation
```

| Record | Appears when | Does not appear |
| --- | --- | --- |
| `User` | First sign-in. | — |
| `Repository` | The API accepts a GitHub URL or an upload. Status `pending`. | For requests rejected by validation or quota. |
| `SourceUpload` | The API accepts a documentation upload. | For a GitHub source. |
| `IndexJob` | With the `Repository`, and again on each user retry. | Never for a rejected request. |
| `File` | The worker has fetched, filtered, and redacted the source. One row per kept file. | For skipped, binary, oversized, or credential files. |
| `CodeChunk` | A kept file has been split. Documentation sections are chunks too, marked by `chunk_kind`. | For skipped files. |
| `Embedding` | The embedder fills `CodeChunk.embedding`. | Before chunking. Questions never see a chunk without one, because the source is not `ready` until all are filled. |
| `Query` | A question is accepted for a `ready` source, before retrieval. The evaluation command also creates queries. | During ingestion, or for a source that is not `ready`. |
| `QueryContext` | Retrieval has produced candidates for a `Query`. | For a query rejected before retrieval. |
| `Citation` | Validation has accepted a marker in the answer. | For insufficient or failed queries. |
| `EvalRun` | The offline evaluation command starts. | On the user path. |
| `Evaluation` | The evaluation command has scored one golden case. | On the user path. A missing evaluation never affects an answer. |

## Lifecycle

```mermaid
sequenceDiagram
  participant API
  participant Worker
  participant DB as PostgreSQL
  participant Eval as Eval command

  API->>DB: Repository pending, IndexJob queued
  Worker->>DB: IndexJob running
  Worker->>DB: File rows
  Worker->>DB: CodeChunk rows with embeddings
  Worker->>DB: Repository repo_map, ready
  API->>DB: Query running
  API->>DB: QueryContext rows
  API->>DB: Query answered or insufficient
  API->>DB: Citation rows
  Note over API,DB: User has the answer here
  Eval->>DB: EvalRun
  Eval->>API: Ask each golden question
  Eval->>DB: Evaluation per case
```

## Relationships

```mermaid
erDiagram
  User ||--o{ Repository : owns
  Repository ||--o{ IndexJob : indexed_by
  Repository ||--o| SourceUpload : stores
  Repository ||--o{ File : contains
  File ||--o{ CodeChunk : splits_into
  Repository ||--o{ Query : answers
  Query ||--o{ QueryContext : retrieved
  CodeChunk ||--o{ QueryContext : candidate_in
  Query ||--o{ Citation : cites
  CodeChunk ||--o{ Citation : cited_as
  EvalRun ||--o{ Evaluation : contains
  Query ||--o| Evaluation : scored_by

  User {
    uuid id
    string email
  }
  Repository {
    uuid id
    uuid owner_id
    string source_kind
    string origin
    string commit_sha
    string status
    string embedding_model
    text repo_map
  }
  IndexJob {
    uuid id
    uuid repository_id
    int attempt
    string status
    string stage
    timestamp lease_expires_at
  }
  SourceUpload {
    uuid repository_id
    string filename
  }
  File {
    uuid id
    uuid repository_id
    string path
    string file_kind
    string language
    text text
  }
  CodeChunk {
    uuid id
    uuid file_id
    string chunk_kind
    string symbol_name
    string section_title
    string identifiers
    int start_line
    int end_line
    vector embedding
  }
  Query {
    uuid id
    uuid repository_id
    string origin
    string question
    string status
    string prompt_version
  }
  QueryContext {
    uuid query_id
    uuid chunk_id
    string label
    int fused_rank
    bool sent_to_model
  }
  Citation {
    uuid query_id
    int ordinal
    uuid chunk_id
    int start_line
    int end_line
  }
  EvalRun {
    uuid id
    string eval_set_version
    string app_version
  }
  Evaluation {
    uuid id
    uuid run_id
    string case_id
    uuid query_id
    bool retrieval_hit
    float citation_support
  }
```

The ER diagram shows key fields only. The tables below are complete.

## User

| Field | Meaning |
| --- | --- |
| `id` | User id. Every ownership check compares against it. |
| `email` | Login identity. One row per email. |
| `created_at` | First sign-in. |

## Repository

Created at accept time.

| Field | Meaning |
| --- | --- |
| `id` | Source id used by later questions. |
| `owner_id` | Owning user. Every query filters on it. |
| `source_kind` | `github` or `documentation`. |
| `origin` | Normalized `owner/repo` for GitHub, or the upload name. |
| `requested_ref` | Branch or tag from the URL. Empty means the default branch. |
| `commit_sha` | Commit the source is pinned to. Set by the fetch stage. |
| `status` | `pending`, `indexing`, `ready`, or `failed`. |
| `error_code`, `error_message` | Why the latest attempt failed. Cleared when the source becomes `ready`. |
| `embedding_model`, `embedding_dims` | Model used for every chunk in this source. The question is embedded with the same model. |
| `repo_map` | Repository outline, at most 2,000 tokens. |
| `file_count`, `chunk_count`, `indexed_bytes` | Shown on the `ready` source. |
| `created_at`, `ready_at` | Accept time and ready time. |

Invariants:

- Questions are accepted only when `status = ready`.
- `ready` is final. Indexing a newer commit means adding the repository again as a new source.

## SourceUpload

The bytes of one documentation upload. One row per documentation source, deleted with the repository. A GitHub source has no row.

| Field | Meaning |
| --- | --- |
| `repository_id` | The source. Also the primary key. |
| `filename` | Name of the uploaded file. |
| `data` | File bytes. |
| `created_at` | When the upload was stored. |

## IndexJob

One row per indexing attempt. It is also the work queue.

| Field | Meaning |
| --- | --- |
| `id` | Job id. |
| `repository_id` | Source being indexed. |
| `attempt` | 1-based. Automatic retries and user retries both increment it. |
| `status` | `queued`, `running`, `succeeded`, or `failed`. |
| `stage` | `fetch`, `extract`, `filter`, `chunk`, `embed`, `map`, or `done`. Shown in the UI. |
| `lease_expires_at` | Extended by the worker's heartbeat. The reaper re-queues expired jobs. |
| `files_seen`, `files_kept` | Counts after extraction and filtering. |
| `files_skipped` | Counts by reason: binary, size, vendor, credential, decode. |
| `secrets_redacted` | Number of redactions applied. |
| `tokens_embedded`, `embedding_cost_usd` | Cost of the attempt. |
| `description_cost_usd` | Answer-model cost of the code descriptions. Empty when none were written. |
| `error_code`, `error_message`, `retryable` | Failure detail. |
| `started_at`, `finished_at` | Attempt timing. |
| `created_at` | When the attempt was queued. The worker claims the oldest `queued` row. |

Invariant: at most one `queued` or `running` job per repository, enforced by a partial unique index.

## File

Created after filtering and redaction. One row per kept path.

| Field | Meaning |
| --- | --- |
| `id` | File id. |
| `repository_id` | Owning source. |
| `path` | Path relative to the repository or upload root. Unique per source. |
| `file_kind` | `code` or `documentation`. |
| `language` | Detected language or documentation format. |
| `text` | Redacted, decoded UTF-8 text. Inspection and permalinks use it. |
| `byte_size`, `line_count` | Size of `text`. |
| `redaction_count` | Secrets replaced in this file. |

## CodeChunk

Created when a file is split. Documentation sections are chunks too.

| Field | Meaning |
| --- | --- |
| `id` | Chunk id. |
| `repository_id`, `file_id` | Location. `repository_id` is denormalized so searches filter on one column. |
| `ordinal` | Order of the span inside the file. |
| `chunk_kind` | `code` or `documentation`. |
| `symbol_name`, `symbol_kind` | Function, class, or method, when a supported parser found one. |
| `section_title` | Heading path for documentation sections, for example `Persistence > Checkpointers`. |
| `start_line`, `end_line` | Inclusive, 1-based lines in `File.text`. |
| `text` | Span text, as sent to the embedding model and the generator. |
| `token_count` | Used for packing the context budget. |
| `identifiers` | Identifier parts, separated by spaces (`create_agent` gives `create agent`). |
| `path` | Copy of `File.path`. A generated column cannot read another table, and search has to match the path. |
| `search_tsv` | Generated `tsvector`, `simple` configuration, over text, identifiers, symbol name, section title, and path. Slashes and dots in the path are turned into spaces first, because `simple` indexes words and drops file-path tokens. GIN index. `simple` does not stem words, so identifier spellings stay intact. |
| `embedding` | Vector from `Repository.embedding_model`. No fixed dimension, because each source records its own model. No approximate index: search is an exact distance ordering inside one source. An approximate index filtered by source can silently drop matches. At most about 16,000 chunks per source keeps that fast. Task 10 decides on an index from measurements. |
| `description`, `description_embedding` | One or two plain-English sentences about a code chunk outside tests, written by the answer model at index time, and their vector. Retrieval searches the vectors as a second semantic list. Empty for documentation, tests, and when the model was unavailable. |

Invariants:

- `start_line` and `end_line` fall inside the file's line count.
- `embedding` is set for every chunk of a `ready` source.

`CodeChunk.text` duplicates part of `File.text`. That costs less than slicing file text on every search.

## Embedding

An embedding is not a separate table. It is `CodeChunk.embedding`, with the model recorded once on `Repository`.

| Property | Value |
| --- | --- |
| Created | During the embed stage, in batches. |
| Model | `Repository.embedding_model`. One model per source. |
| Question vector | Computed per query and not stored. |
| Model change | Applies to sources created afterwards. Existing sources keep their model and are queried with it. |

A separate table pays off only when one chunk needs vectors from several models at once, which the MVP doesn't do.

## Query

Created when a question is accepted, before retrieval.

| Field | Meaning |
| --- | --- |
| `id` | Query id. |
| `repository_id` | Source being asked. Ownership is checked through it. |
| `origin` | `user` or `eval`. |
| `question` | Raw question. |
| `target_path`, `target_start_line`, `target_end_line` | Optional target from the UI. |
| `retrieval_mode` | `general` or `scoped`. |
| `status` | `running`, `answered`, `insufficient`, or `failed`. |
| `insufficient_reason` | `gate`, `model`, or `no_valid_citation`. |
| `answer` | Validated answer with citation markers. |
| `prompt_version` | Version of the prompt template. |
| `llm_model`, `embedding_model` | Exact model identifiers used. |
| `input_tokens`, `output_tokens`, `cost_usd` | Usage. |
| `first_token_ms`, `latency_ms` | Measured against NFR-001. |
| `error_code` | For `failed`. |
| `created_at`, `completed_at` | Timing. |

Several queries can share one source. Asking again never touches files or chunks.

## QueryContext

The retrieval trace. One row per candidate chunk considered for a query. These rows let a bad answer be reproduced and let evaluation separate retrieval misses from generation errors.

| Field | Meaning |
| --- | --- |
| `query_id`, `chunk_id` | The candidate. |
| `semantic_rank`, `semantic_distance` | Position and distance in vector search. Empty if not found there. |
| `lexical_rank`, `lexical_score` | Position and score in full-text search. Empty if not found there. |
| `fused_rank` | Rank after reciprocal-rank fusion. |
| `sent_to_model` | Whether the chunk fit the budget and was in the prompt. |
| `label` | `S1`..`Sn` when sent. |

## Citation

One row per validated marker in an answer.

| Field | Meaning |
| --- | --- |
| `query_id` | Owning query. |
| `ordinal` | Order of the marker in the answer. |
| `chunk_id` | The cited chunk. Empty for a `MAP` citation. |
| `kind` | `span` or `map`. |
| `start_line`, `end_line` | Cited lines. They lie inside the chunk's range and equal the whole chunk when the model gave no lines. |
| `answer_offset` | Character offset of the marker in `Query.answer`, so the UI can attach the source to its sentence. |

Invariant: every span citation has a `QueryContext` row for the same query and chunk with `sent_to_model = true`.

## EvalRun

One execution of the offline evaluation command.

| Field | Meaning |
| --- | --- |
| `id` | Run id. |
| `eval_set_version` | Version of the golden set file. |
| `app_version` | Code revision. |
| `config` | Snapshot of the prompt version, models, chunk size, retrieval sizes, and gate threshold. |
| `summary` | Aggregate metrics, as defined in [evaluation.md](evaluation.md). A run from a series also holds `series`: its id, the ids of its runs, and the series mean with the unstable cases. |
| `passed` | Whether the release gate thresholds were met; for a series, by its mean. |
| `started_at`, `finished_at` | Timing. |

## Evaluation

The result for one golden case in one run. The case was asked through the real query pipeline, so it links to a `Query` with `origin = eval`.

| Field | Meaning |
| --- | --- |
| `id` | Result id. |
| `run_id` | Owning run. |
| `case_id` | Golden case id. |
| `query_id` | The query the case produced. |
| `expected_answerable` | From the case. |
| `retrieval_hit`, `retrieval_rank` | Whether an expected location was sent to the model, and at which rank. |
| `citation_hit` | Whether an expected location was cited. |
| `citation_support` | Share of citations whose span supports the attached claim, judged by a model. |
| `groundedness` | Share of claims backed by a citation, judged by a model. |
| `abstention_correct` | Whether answering or abstaining matched `expected_answerable`. |
| `judge_model`, `judge_notes` | Who judged and why. |
| `latency_ms` | Copied from the query. |

The ingestion worker and the user-facing query path never write `EvalRun` or `Evaluation`.

## Deletion

Deleting a `Repository` cascades to its `SourceUpload`, `IndexJob`, `File`, `CodeChunk`, `Query`, `QueryContext`, `Citation`, and the `Evaluation` rows of its queries. Deleting a `User` deletes their repositories the same way. `EvalRun` stays; it is not owned by a user.
