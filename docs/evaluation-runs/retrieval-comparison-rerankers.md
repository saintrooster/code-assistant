# Cross-encoder comparison: MiniLM-L6 vs jina-turbo vs bge-reranker-v2-m3

This run compared three rerankers before full-text search switched to matching any content word. The rerankers rescore the hybrid list built with every-word (AND) full-text search, and the `Answer path` rows use that same search. For the current default and the end-to-end results, see [retrieval-comparison.md](retrieval-comparison.md).

Source `sherlock-project/sherlock@e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`, golden set v3: 65 answerable questions with 134 labelled line ranges over 310 indexed chunks. Generated 2026-11-30T17:50:40+00:00 by `python -m app.retrieval_bench`; no answer model is called.

**Recall@k** is the share of questions with at least one labelled range in the top k chunks (labelled ranges are alternatives; this is the rule behind `recall_at_12` in `app.eval`). **Coverage@10** is the share of all labelled ranges in the top 10. Latency is per question on a laptop CPU, including the SQL searches; the question embedding is cached and excluded.

## Ranking only

| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Cov@10 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 24.6% | 49.2% | 53.8% | 70.8% | 84.6% | 0.398 | 51.9% | 73 |
| Full-text search, every word (AND) | 7.7% | 13.8% | 13.8% | 13.8% | 13.8% | 0.106 | 11.3% | 2 |
| Full-text search, any content word (OR) | 32.3% | 60.0% | 75.4% | 83.1% | 87.7% | 0.499 | 68.3% | 30 |
| Hybrid RRF: vector + FTS-AND | 26.2% | 52.3% | 60.0% | 73.8% | 84.6% | 0.419 | 57.1% | 76 |
| Hybrid RRF: vector + FTS-OR | 40.0% | 60.0% | 75.4% | 84.6% | 95.4% | 0.548 | 65.6% | 102 |
| Hybrid RRF + cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` | 38.5% | 73.8% | 78.5% | 86.2% | 92.3% | 0.562 | 67.4% | 3410 |
| Hybrid RRF + cross-encoder `jinaai/jina-reranker-v1-turbo-en` | 35.4% | 56.9% | 67.7% | 73.8% | 87.7% | 0.498 | 55.8% | 5248 |
| **Hybrid RRF + cross-encoder `BAAI/bge-reranker-v2-m3-int8`** | 52.3% | 70.8% | 76.9% | 86.2% | 90.8% | 0.635 | 65.9% | 42303 |

Rerankers rescore the first 40 fused candidates; at least one labelled range is among them for 93.8% of questions, which caps what any reranker can reach.

## Full answer path

The real `retrieve()` adds the README opening, loop context and per-file limits, then packs at most 12 spans. Only those sent spans count here.

| Retrieval in the answer path | Hit@3 | Hit@5 | Hit@12 (sent) | MRR |
|---|---:|---:|---:|---:|
| Answer path (RRF, FTS-AND) | 55.4% | 63.1% | 83.1% | 0.407 |
| Answer path + Xenova/ms-marco-MiniLM-L-6-v2 | 78.5% | 80.0% | 89.2% | 0.577 |
| Answer path + jinaai/jina-reranker-v1-turbo-en | 60.0% | 73.8% | 87.7% | 0.490 |
| Answer path + BAAI/bge-reranker-v2-m3-int8 | 70.8% | 78.5% | 87.7% | 0.622 |

Reranker scores are cached per question and chunk, so these rows reuse the scores from the table above; see it for latency.

## Recall@10 by category

| Strategy | docs | explain | injection | locate | structure |
|---|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 86.7% | 46.7% | 60.0% | 70.0% | 90.0% |
| Full-text search, every word (AND) | 20.0% | 6.7% | 0.0% | 15.0% | 20.0% |
| Full-text search, any content word (OR) | 93.3% | 100.0% | 60.0% | 80.0% | 60.0% |
| Hybrid RRF: vector + FTS-AND | 93.3% | 53.3% | 60.0% | 70.0% | 90.0% |
| Hybrid RRF: vector + FTS-OR | 93.3% | 80.0% | 80.0% | 75.0% | 100.0% |
| Hybrid RRF + cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` | 93.3% | 73.3% | 80.0% | 85.0% | 100.0% |
| Hybrid RRF + cross-encoder `jinaai/jina-reranker-v1-turbo-en` | 86.7% | 73.3% | 60.0% | 80.0% | 50.0% |
| Hybrid RRF + cross-encoder `BAAI/bge-reranker-v2-m3-int8` | 93.3% | 86.7% | 80.0% | 85.0% | 80.0% |

Questions per category: docs 15, explain 15, injection 5, locate 20, structure 10.

Per-question ranks for every strategy: [retrieval-comparison-rerankers.json](retrieval-comparison-rerankers.json).
## Latency note

The `p50 ms` column above is single-pass wall time measured while three models shared one process on a laptop that throttled during the run; for the rerankers it overstates the cost. A separate timing (best of two uncached runs per question, median over the 65 questions, 40 candidates each) gives **MiniLM-L6 1.15 s** (p95 1.27 s) and **jina-reranker-v1-turbo 1.9 s**. bge-reranker-v2-m3 (int8) took 18.6 s on a single 40-candidate question.
