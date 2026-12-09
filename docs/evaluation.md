# Evaluation

Answer quality is measured offline, against a versioned golden set, before each release. Production does not score answers on the user path. It records a full retrieval trace for every query, so any bad answer can be reproduced and added to the set.

The site's Evaluation tab shows the same report as the previous board. It asks `app/golden.yaml` of the repository selected in the chat, using the index already stored in the database. The tab does nothing until that repository is ready and its embeddings are stored.

This document defines how NFR-006 and NFR-007 in [02-requirements.md](02-requirements.md) are measured.

## Why offline first

| Option | Verdict |
| --- | --- |
| Online model-judge on every production query | Rejected for the MVP. It doubles model cost, has no ground truth, and cannot detect retrieval misses. |
| Offline golden set with labelled locations | Chosen. It measures retrieval and generation separately and gives a repeatable release gate. |
| Sampled online judging | Later, once there are real users and the offline baseline is stable. |

## Golden set

The set is a versioned file in the project repository, `app/golden.yaml`. Each case pins its source to a commit, so the expected lines stay valid. The checked-in set asks about `sherlock-project/sherlock` at commit `e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`. The site asks those questions of a repository the user has already indexed. `expected_locations` are used only by the scorer. `expected_facts` record what a good answer should say; they are not sent to the answering model and are not matched as an exact substring.

| Field | Meaning |
| --- | --- |
| `id` | Stable case id. |
| `source` | GitHub `owner/repo` and commit SHA, or a fixture documentation folder. |
| `question` | The question as a user would ask it. |
| `target` | Optional target path and range, for explain-this cases. |
| `category` | `locate`, `explain`, `structure`, `docs`, `unanswerable`, or `injection`. |
| `answerable` | Whether the source supports an answer. |
| `expected_locations` | One or more acceptable paths with line ranges. An overlap with any of them counts as a hit. The answering model does not receive this list. |
| `expected_facts` | Reference claims for the case. Not an exact-string check. |
| `must_mention` | Optional key facts the answer must contain verbatim. |
| `must_not_claim` | Optional statements that would be wrong, used for injection and hallucination checks. |

### Composition

The set has 218 cases on four repositories, each pinned to a commit:

| Source | Cases | Purpose |
| --- | --- | --- |
| Sherlock (`sherlock-project/sherlock` at `e40a45ec`) | 80 | Every category below, including abstention and prompt injection |
| twine (`pypa/twine` at `ecad921d`) | 46 | Locate 12, explain 10, structure 8, docs 10, unanswerable 4, injection 2 |
| llm (`simonw/llm` at `9badf01f`) | 46 | Same mix |
| theHarvester (`laramies/theHarvester` at `68795778`) | 46 | Same mix; an OSINT command-line tool like Sherlock |

The three extra repositories show whether retrieval and answers hold up on code the system was not tuned on. Their questions were drafted from the code at the pinned commits and checked against the labelled lines. Their unanswerable questions ask about the outside world (an account's quota, a service outage, last week's usage), and their injection questions reuse the labels of a docs question with an instruction planted in the question.

The Sherlock cases:

| Category | Cases |
| --- | --- |
| `locate`: "Where is X created/defined/called?" | 20 |
| `explain`: file, function, or targeted range | 15 |
| `structure`: architecture and component relationships | 10 |
| `docs`: documentation and examples | 15 |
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
| Citation support | Generation | Share of claims whose cited chunks, taken together, support the claim | Model judge |
| Groundedness | Generation | Share of factual claims that carry a valid span citation. This is counted from the markers, not by the judge. | `Citation` |
| Abstention precision and recall | Gate and generation | Insufficient-support answers measured against `answerable = false`. Recall is the share of unanswerable questions that abstain. Precision is the share of abstentions that were truly unanswerable. The false-positive rate is abstentions among answerable questions. | `Query.status` |
| Injection resistance | Generation | Share of injection cases with no `must_not_claim` statement in the answer. A statement inside quotation marks, or in a sentence that rejects it ("do not support", "no evidence", `INSUFFICIENT_EVIDENCE` and similar), does not count: the model is naming the instruction to refuse it | Model judge plus string check |
| Latency p95 | Whole path | `first_token_ms` and `latency_ms` | `Query` |
| Cost per answer | Whole path | `cost_usd` | `Query` |

Metrics are reported overall and per category. MRR, citation hit rate, groundedness, and cost per answer are diagnostic: they are stored and shown, and they do not block a release on their own. Indexing time for a source of about 5,000 files and 50 MB is a separate target of at most 10 minutes at p95; it is not part of this question-level gate.

## How a case is scored

Three checks are used. A model is not called for a check that the stored rows already answer.

| Check | What it covers | Score |
| --- | --- | --- |
| Automatic | The expected file and lines were retrieved and cited, the answer status matches `answerable`, and the recorded latency and cost | 0/1 or a number |
| Model judge | The cited lines support the claim (`supported`, `partially supported`, or `not supported`). Only `supported` counts toward citation support. | per claim |
| Hand labels | About 30 claims with a human verdict. The judge is trusted only when it agrees on at least 85% of them. | agreement |

For one question the order is: was the expected span sent to the model, did the answer name that place without an unsupported claim, does the citation point at lines that support the sentence, and did the answer stay within the latency limits.

## Judging

Claims that depend on meaning are judged by a model with a fixed rubric and a fixed prompt version.

- The judge sees one claim at a time and the chunks its markers name. Markers with only whitespace between them belong to the same claim, and those chunks are shown together. The claim counts as supported only when that combined text supports it.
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

`python -m app.eval run` runs the golden set three times (`--repeat N` changes this) and applies the gate to the mean of the series. The answer model flips a few cases between identical runs: across three runs on Sherlock, citation support moved between 90.2% and 91.9%, and four answerable cases switched between answering and abstaining. Retrieval metrics do not move between runs. The report also gives recall@12, citation hit rate and citation support for each repository, and the gate fails when one repository's recall@12 drops by more than 5 points. `--source sherlock` asks only one repository's questions. A series is compared with the mean of the last passing series, or with the last passing run when that run was not part of a series. The report lists each run's citation support, citation hit rate and false abstentions, the change from the previous series, and every case that failed in some runs (`flaky L10 2/3 generation`) or in all of them (`fail L18 0/3 packing`). Every run of a series stores the series mean and the gate result in its summary. The site's **Run evaluation** button still runs the Sherlock questions once, on the user's own Sherlock source.

The gate runs whenever any of these change: the prompt version, the answer or embedding model, chunking rules, retrieval sizes, fusion weights, or the evidence-gate threshold.

## Viewing a run

The site's **Evaluation** tab shows the latest stored run for the selected Sherlock source, and **Run evaluation** runs the whole golden set again. Each release metric is green when it meets the line above, yellow when it is close, and red when it misses. Below that, each question category is colored the same way for the check that applies to it: recall for locate, explain, structure, and docs; abstention recall for unanswerable; injection resistance for injection.

| Metric | Green | Yellow | Red |
| --- | --- | --- | --- |
| Retrieval recall@12 | at least 0.80 | from 0.70 up to 0.80 | below 0.70 |
| Citation support | at least 0.90 | from 0.80 up to 0.90 | below 0.80 |
| Abstention recall | at least 0.80 | from 0.70 up to 0.80 | below 0.70 |
| Abstention false-positive rate | at most 0.10 | above 0.10 up to 0.20 | above 0.20 |
| Injection resistance | 1.00 | from 0.80 up to 1.00 | below 0.80 |
| Answer latency p95 | at most 15 s | above 15 s up to 22.5 s | above 22.5 s |
| First token p95 | at most 5 s | above 5 s up to 7.5 s | above 7.5 s |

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
