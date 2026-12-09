# Plain-language descriptions of code chunks

Date: 2026-12-09. Golden set version 5: 200 questions on four repositories. Answer model `gpt-6-luna`, embeddings `text-embedding-3-small`, prompt version 3, no reranker. Documentation and tests take at most 4 of 12 spans, as in [the previous run](doc-quota-2026-12-09.md).

## Why

After the documentation limit, 21 code questions still failed at packing and 6 at retrieval, mostly in llm and theHarvester. In those questions the code ranked low in both searches. Questions are asked in plain language, and the code is not written that way.

HyDE would write a guess at the code before searching, but that is one more model call on every question. First-token p95 was already 4.4 s on a slow day, against a gate of 5 s. A description written once at index time does not add any time to answers.

## Change

At index time, the answer model writes one or two plain-English sentences for each code chunk outside tests, eight chunks per call. The description says what the code does and when it runs, and names the flags, settings and files it handles. Each description is embedded. Retrieval searches the code vectors and the description vectors as two lists and fuses them with RRF into one semantic list. A failed model call leaves those chunks without descriptions, and indexing goes on. The setting is `INDEX_DESCRIPTIONS`, on by default.

Example: the description written for `resolve_sources` in theHarvester reads: "When resolving a source selection, this splits comma-separated values, expands `all` to passive sources and capability selectors to matching sources, and accepts source names without regard to case." Without descriptions, this function ranked 141st for HV-E01, "How does `-b` decide which sources to run?" The experiment fixed this question. After re-indexing, with descriptions written again, it still fails (see below).

## Variants tried (retrieval only)

The same check as before: the answer path without the model, on 185 answerable questions. The descriptions were written once for the experiment ($0.12 for 2,529 chunks).

| Variant | All | sherlock | twine | llm | theHarvester | Docs questions |
|---|---:|---:|---:|---:|---:|---:|
| Code vectors only | 85.4% | 95.4% | 92.5% | 77.5% | 70.0% | 95.6% |
| Nearest of code or description | 89.2% | 90.8% | 95.0% | 87.5% | 82.5% | 95.6% |
| **Code and description lists fused (RRF)** | **90.8%** | 96.9% | 95.0% | 85.0% | 82.5% | 97.8% |

"Nearest of" fixed 14 questions and broke 7, four of them on Sherlock. Fusing the lists fixed 10 and broke none, so it was built.

Measured on the real code after re-indexing: **89.7%**. The descriptions were written again during re-indexing, and the model words them a little differently each time, so 8 questions came out differently from the experiment. The differences come from writing the descriptions, not from the search. Once a source is indexed, its search is deterministic.

## Series after the change

Series `ec683c6c`, `df9b2c69`: **passed**. This series has **two runs**, not the usual three. A third run was started and stopped, and it is not counted.

| Metric | Before | After |
|---|---:|---:|
| Hit@12 | 85.4% | **89.7%** |
| MRR | 0.465 | **0.546** |
| Citation hit | 72.6% | **78.1%** |
| Citation support | 92.3% (92.3 · 93.6 · 90.9) | 92.9% (93.9 · 91.9) |
| Abstention recall | 100% | 100% |
| False-positive abstention | 8.5% | **7.0%** |
| Injection resistance | 100% | 100% |
| First-token p95 | 2.6 s | 3.4 s |
| Questions failing in all runs | 40 | **32** |

| Repository | Hit@12 | Citation hit | Citation support |
|---|---:|---:|---:|
| sherlock | 95.4% | 83.1% | 89.7% |
| twine | 95.0% | 88.7% | 95.9% |
| llm | **90.0%** (was 77.5%) | 81.2% (was 65.0%) | 93.6% |
| theHarvester | 75.0% (was 70.0%) | 56.2% | 94.5% |

Questions that fail in all runs: 18 at packing (was 21), 13 at generation and 1 at retrieval (was 6). The model now cites the right code in 78% of answers instead of 73%, and false-positive abstention fell. Citation support stayed within the run-to-run noise. Retrieval adds one exact vector query per question. The higher first-token p95 depends on the provider, which varied by more than this between earlier series.

## Cost

Indexing the four repositories took 6.5 minutes. The descriptions cost $0.12: theHarvester $0.077, llm $0.032, Sherlock $0.009, twine $0.007. The cost is stored per attempt in `index_job.description_cost_usd`.

## Still open

- theHarvester is the weakest repository at 75%. Its 9 remaining packing failures are spread over `source_catalog.py` (3), `source_runner.py` (2) and four other files. HV-E01 is one of them.
- L18 expects only test files. Tests get no descriptions and share the four spans left for documentation and tests.
- 13 questions fail at generation: the code is sent, but the answer misses it or cites something else.
- Unanswerable and injection questions exist only for Sherlock.
