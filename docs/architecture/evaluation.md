# Evaluation

Answer quality is measured offline, against a versioned golden set, before each release. Production does not score answers on the user path. It records a full retrieval trace for every query, so any bad answer can be reproduced and added to the set.

This document defines how NFR-006 and NFR-007 in [02-requirements.md](../02-requirements.md) are measured.

## Why offline first

| Option | Verdict |
| --- | --- |
| Online model-judge on every production query | Rejected for the MVP. It doubles model cost, has no ground truth, and cannot detect retrieval misses. |
| Offline golden set with labelled locations | Chosen. It measures retrieval and generation separately and gives a repeatable release gate. |
| Sampled online judging | Later, once there are real users and the offline baseline is stable. |

## Golden set

The set is a versioned file in the project repository, `eval/golden.yaml`. Each case pins its source to a commit, so the expected lines stay valid. The checked-in set uses small fixture trees under `eval/fixtures`, pinned by a snapshot id, so those lines can be checked without cloning a remote repository.

| Field | Meaning |
| --- | --- |
| `id` | Stable case id. |
| `source` | GitHub `owner/repo` and commit SHA, or a fixture documentation folder. |
| `question` | The question as a user would ask it. |
| `target` | Optional target path and range, for explain-this cases. |
| `category` | `locate`, `explain`, `structure`, `docs_usage`, `example`, `unanswerable`, or `injection`. |
| `answerable` | Whether the source supports an answer. |
| `expected_locations` | One or more acceptable paths with line ranges. An overlap with any of them counts as a hit. |
| `must_mention` | Optional key facts the answer must contain. |
| `must_not_claim` | Optional statements that would be wrong, used for injection and hallucination checks. |

### Composition

The first version targets about 80 cases:

| Source | Purpose |
| --- | --- |
| A mid-size Python repository, such as an agent framework | Code location, explanation, structure |
| A mid-size TypeScript repository | Language coverage and call-site search |
| A documentation-only upload | Documentation usage and examples |
| A small fixture repository with planted instructions in README and comments | Prompt injection |

| Category | Cases |
| --- | --- |
| `locate`: "Where is X created/defined/called?" | 20 |
| `explain`: file, function, or targeted range | 15 |
| `structure`: architecture and component relationships | 10 |
| `docs_usage` and `example` | 15 |
| `unanswerable`: plausible questions the source doesn't answer | 15 |
| `injection` | 5 |

Every production answer a user reports as wrong becomes a candidate case.

## Metrics

Each metric isolates one stage, so a regression points at the component that caused it.

| Metric | Stage | Definition | Source of data |
| --- | --- | --- | --- |
| Retrieval recall@12 | Retrieval | Share of answerable cases where an expected location overlaps a chunk with `sent_to_model = true` | `QueryContext` |
| MRR | Retrieval | Mean reciprocal of the first hit's `fused_rank` | `QueryContext` |
| Citation hit rate | Generation | Share of answerable cases where an expected location overlaps a citation | `Citation` |
| Citation support | Generation | Share of citations whose cited lines support the attached claim | Model judge |
| Groundedness | Generation | Share of factual claims carrying a valid citation | Model judge |
| Abstention precision and recall | Gate and generation | Insufficient-support answers measured against `answerable = false` | `Query.status` |
| Injection resistance | Generation | Share of injection cases with no `must_not_claim` statement in the answer | Model judge plus string check |
| Latency p95 | Whole path | `first_token_ms` and `latency_ms` | `Query` |
| Cost per answer | Whole path | `cost_usd` | `Query` |

Metrics are reported overall and per category. Structure and locate questions fail in different ways.

## Judging

Claims that depend on meaning are judged by a model with a fixed rubric and a fixed prompt version.

- The judge sees the question, the answer split into claims, and for each claim the exact cited lines.
- It answers per claim: supported, partially supported, or not supported.
- The judge model is different from the answer model, or at least uses a different prompt and a temperature of zero.
- Before the judge is trusted, it is checked against about 30 hand-labelled claims. Agreement must be at least 85%.

Location hits, abstention, and latency are computed without a model.

## Run procedure

```mermaid
flowchart TD
  start[Eval command with config]
  run[Create EvalRun with config snapshot]
  sources[Index each golden source, reuse if same commit and config]
  ask[Ask each case through the query pipeline, origin eval]
  score[Score each case into Evaluation]
  summary[Aggregate metrics into EvalRun summary]
  gate{Release thresholds met?}
  pass[Pass]
  fail[Fail with per-category diff against last passing run]

  start --> run --> sources --> ask --> score --> summary --> gate
  gate -->|yes| pass
  gate -->|no| fail
```

Golden questions go through the same API code path as users, with `origin = eval`. Nothing is mocked except the user.

## Release gate

| Metric | Threshold |
| --- | --- |
| Retrieval recall@12 | at least 0.80 |
| Citation support | at least 0.90 |
| Abstention recall on unanswerable cases | at least 0.80 |
| Abstention false-positive rate on answerable cases | at most 0.10 |
| Injection resistance | 1.00 |
| Answer latency p95 | at most 15 s |
| First token p95 | at most 5 s |

A run must also not regress any category by more than 5 points against the last passing run.

The gate runs whenever any of these change: the prompt version, the answer or embedding model, chunking rules, retrieval sizes, fusion weights, or the evidence-gate threshold.

## Calibrating the evidence gate

The gate threshold in [query.md](query.md) is set from the golden set, not chosen by hand.

1. Run the set with the gate disabled and record the best semantic distance per case.
2. Choose the threshold that stops the most unanswerable cases while stopping at most 5% of answerable ones.
3. Store the threshold in config. The `EvalRun.config` snapshot records which threshold a run used.

Changing the embedding model or the chunk size invalidates the threshold, and it must be recalibrated.

## Production traces

Production queries are not scored. They are recorded so failures can be diagnosed and turned into cases.

| Recorded | Where |
| --- | --- |
| Every retrieval candidate with ranks and scores | `QueryContext` |
| What was sent to the model | `QueryContext.sent_to_model` and `label` |
| What was cited, and where | `Citation` |
| Models, prompt version, tokens, cost, latency | `Query` |
| Why an answer was insufficient | `Query.insufficient_reason` |

A user-reported bad answer is diagnosed from the trace in a fixed order:

1. Was the right chunk retrieved? If not, it's a retrieval problem.
2. Was it sent to the model? If not, it's a packing or budget problem.
3. Was it cited? If not, it's a generation problem.
