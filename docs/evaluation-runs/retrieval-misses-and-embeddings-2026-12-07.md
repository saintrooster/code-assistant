# After the fine-tune: is the reranker needed, the three misses, and a larger embedding model

This continues the [failed reranker fine-tune](retrieval-reranker-finetune-2026-12-06.md). Three questions were tested end to end on [`sherlock-project/sherlock@e40a45e`](https://github.com/sherlock-project/sherlock/tree/e40a45ec2a074b90703b3b4b842c8a3adbd6ada3) with the 80-question golden set: whether the reranker is needed at all, why three answerable questions miss, and whether `text-embedding-3-large` is better than `text-embedding-3-small`. **No change is adopted. The default stays `text-embedding-3-small` without a reranker.** One safety change is added: a source indexed with another embedding model must be reindexed before it can be searched.

## 1. The reranker is not needed

Every configuration sends the model the same 12 spans whether or not MiniLM-L6 reorders them (Hit@12 95.4% in all four runs). The answers are no better with it.

| Run | Reranker | Hit@12 | Citation hit | Citation support | Latency p95 |
|---|---|---:|---:|---:|---:|
| `4f13f966` | none | 95.4% | 86.2% | 90.2% | 6.2 s |
| `9b597720` | none | 95.4% | 83.1% | 91.9% | 9.1 s |
| `90656595` | MiniLM-L6 | 95.4% | 81.5% | 90.7% | 8.7 s |
| `8f88960b` | MiniLM-L6 | 95.4% | 83.1% | 87.9% | 5.8 s |

The reranker stays off by default (`RETRIEVAL_RERANKER` unset); it costs about 1.2 s of CPU per question. Latency p95 moves between 4.5 s and 9.1 s with identical settings: it is the answer provider's latency, not retrieval, which takes about 0.1 s.

## 2. The three misses have three causes

These are the answerable questions whose labelled range is never among the 12 spans sent to the model.

| Case | Question | Where the right chunk was | Cause |
|---|---|---|---|
| L18 | Where are the tests of Sherlock's behavior? | Fused ranks 2–7 | The packing rule gives the whole `tests/` directory two spans, and the two chosen were not the labelled files. |
| L02 | Where is the main logic for searching accounts by username defined? | Fused rank 96, vector rank 108 of 310 | The question and the 794-token `sherlock()` chunk are far apart in embedding space, although its docstring says "Checks for existence of username on various social media sites". A code-like rewrite of the question ranks it 6th. |
| L03 | Where are the social-network definitions used for the search loaded? | Fused rank 37 | Large `data.json` chunks share the question's words and fill the top ranks. |

A reranker cannot help L02 (the chunk is outside the 80 candidates) or L18 (the loss happens after ranking). A larger answer model cannot help any of them, because the right code never reaches it.

### Tried and rejected

- **Lift the tests budget when the question mentions tests** (run `a63df11e`). L18's labelled files reached the model, but the claim check moved its answer, a list of test files, to "Unverified", so L18 still failed. I04 ("Find how the tests are run…") regressed: the extra test spans pushed `tox.ini` out of the 12. Reverted.
- **Symbol cards**: a second embedding per function from its path, name, signature and docstring. Retrieval only, 65 answerable questions:

| Variant | Hit@12 (fused) | MRR | L02 rank | L03 rank |
|---|---:|---:|---:|---:|
| Chunks only (now) | 87.7% | 0.548 | 96 | 37 |
| + card, full docstring, best of the two distances | 89.2% | 0.550 | 28 | 37 |
| + card, first paragraph only | 89.2% | 0.539 | 11 | 37 |
| + cards as a third RRF list | 78.5% | 0.394 | 4 | 41 |

Short cards fix L02 but move several locate questions down (L04 18 → 25, L10 5 → 8, L11 4 → 7); as a separate list, 57 cards crowd out the documentation (docs MRR 0.759 → 0.478). Not adopted.

## 3. `text-embedding-3-large` retrieves better, but the answers do not improve

Retrieval only, the same 310 chunks re-embedded in memory, fused with the same any-word full-text search:

| Embeddings | R@1 | R@5 | R@10 | Hit@12 (fused) | MRR |
|---|---:|---:|---:|---:|---:|
| `-small` (now) | 40.0% | 75.4% | 84.6% | 87.7% | 0.548 |
| `-small`, path prepended | 40.0% | 75.4% | 84.6% | 86.2% | 0.554 |
| **`-large`** | **43.1%** | **86.2%** | **93.8%** | 93.8% | **0.603** |
| `-large`, 1536 dimensions | 38.5% | 83.1% | 93.8% | 93.8% | 0.585 |
| `-large`, path prepended | 41.5% | 84.6% | 93.8% | 95.4% | 0.597 |

`-large` moves four questions into the top 12 (L04, L13, L20, I04) and none out. L02 rises from 96 to 52, and L03 does not move.

End to end, eight runs of all 80 questions, without a reranker:

| | `-small` (3 runs) | `-large` (5 runs) | Difference | Permutation p |
|---|---|---|---:|---:|
| Hit@12 of the answer path | 95.4% | **98.5%** | +3.1 pts | retrieval is deterministic |
| MRR | 0.548 | **0.603** | +0.055 | retrieval is deterministic |
| Citation hit | 86.2 · 83.1 · 81.5 | 84.6 · 80.0 · 87.7 · 87.7 · 86.2 | +1.6 pts | 0.51 |
| Citation support (gate ≥ 90%) | 90.2 · 91.9 · 91.9 | 89.5 · 86.1 · 91.3 · 88.3 · 88.5 | −2.6 pts | 0.19 |
| False abstentions | 5.6% mean | 5.2% mean | −0.4 pts | 1.00 |
| Release gate passed | 3 of 3 | 1 of 5 | | |

Runs: `-small` `4f13f966`, `9b597720`, `906446b2`; `-large` `07c654b7`, `c800ea14`, `a04246b4`, `ba14519b`, `2dd5e154`. The p-values shuffle each question's results across the eight runs.

With `-large`, only L03 misses retrieval. The answers, though, are not measurably better. Citation support is lower in four of five runs, so the app would pass its own release gate about one time in five. The model stays `-small`.

The verdicts do not show why. Claim length (median 125–134 characters), claims per answer (1.5–1.7) and the share of partly supported claims are about the same in all eight runs. In some questions (E03, S05) the `-large` answers carry more detailed claims that the cited lines only partly support. That pattern does not hold across the set.

## 4. One run is not enough to judge an answer metric

The answer model runs at temperature 0, yet single questions flip between runs with identical settings: L10 scores 0 → 1 → 0 on `-small`, I04 1 → 0 → 1. Citation support is a mean over about 60 answered questions, so one or two flips move it by 2–3 points. A single run against a 90% gate therefore can fail a good change or pass a bad one. Retrieval metrics have no such noise. A change in answer quality of a few points needs several runs per configuration.

## Changes kept

- **Reindex on an embedding-model change.** Vectors from different models cannot be compared; before this change, switching `EMBEDDING_MODEL` made pgvector fail on every question. `index_outdated()` in [app/ask.py](../../app/ask.py) now stops a question with `index_outdated` in the chat, the HTTP API (409) and the MCP `ask` and `search_code` tools. The Streamlit header offers **Reindex** for such a source, and `POST /sources/{id}/retry` accepts it.
- **120 hand-written validation questions** on three non-Sherlock repositories (twine, llm, theHarvester) for any future reranker training: [training/val_questions.yaml](../../training/val_questions.yaml). On them the fine-tuned v2 reranker still scores above the base model (MRR 0.484 vs 0.448), so this set would not have caught the Sherlock regression either; only the docs category shows it (0.778 without a reranker, 0.554 with v2).

## Open

- L02 might be fixed by HyDE: search with an LLM-written hypothetical code snippet. This adds one model call per question; not tried.
- L03 is not fixed by any retrieval change tried here.
- L18 needs the claim check to accept a list of files as an answer.
