# Retrieval comparison: vector vs FTS vs hybrid RRF vs cross-encoder rerank

Source `sherlock-project/sherlock@e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`, golden set v3: 65 answerable questions with 134 labelled line ranges over 310 indexed chunks. Generated 2026-12-05T22:52:15+00:00 by `python -m app.retrieval_bench`; no answer model is called.

**Recall@k** is the share of questions with at least one labelled range in the top k chunks (labelled ranges are alternatives; this is the rule behind `recall_at_12` in `app.eval`). **Coverage@10** is the share of all labelled ranges in the top 10. Latency is per question on a laptop CPU, including the SQL searches; the question embedding is cached and excluded.

## Ranking only

| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Cov@10 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 24.6% | 49.2% | 53.8% | 70.8% | 84.6% | 0.398 | 51.9% | 65 |
| Full-text search, every word (AND) | 7.7% | 13.8% | 13.8% | 13.8% | 13.8% | 0.106 | 11.3% | 2 |
| Full-text search, any content word (OR) | 32.3% | 60.0% | 75.4% | 83.1% | 87.7% | 0.499 | 68.3% | 22 |
| Hybrid RRF: vector + FTS-AND | 26.2% | 52.3% | 60.0% | 73.8% | 84.6% | 0.419 | 57.1% | 67 |
| Hybrid RRF: vector + FTS-OR | 40.0% | 60.0% | 75.4% | 84.6% | 95.4% | 0.548 | 65.6% | 86 |
| Hybrid RRF: vector + FTS-AND + cross-encoder `jinaai/jina-reranker-v2-base-multilingual` | 40.0% | 61.5% | 72.3% | 83.1% | 90.8% | 0.547 | 65.1% | see note |
| **Hybrid RRF: vector + FTS-OR + cross-encoder `jinaai/jina-reranker-v2-base-multilingual`** | 38.5% | 64.6% | 75.4% | 90.8% | 95.4% | 0.558 | 74.1% | see note |

Rerankers rescore the first 40 fused candidates; at least one labelled range is among them for 93.8% of questions, which caps what any reranker can reach. Reranker scores are cached per question and chunk, so a second reranked list reuses most of them; time rerankers on their own instead (best of two uncached runs on 40 candidates: MiniLM-L6 1.15 s median, 1.27 s p95, on the laptop CPU used here).

## Full answer path

The real `retrieve()` adds the README opening, loop context and per-file limits, then packs at most 12 spans. Only those sent spans count here.

| Retrieval in the answer path | Hit@3 | Hit@5 | Hit@12 (sent) | MRR |
|---|---:|---:|---:|---:|
| Answer path, RRF with FTS-AND | 55.4% | 63.1% | 83.1% | 0.407 |
| Answer path, RRF with FTS-AND + `jinaai/jina-reranker-v2-base-multilingual` | 64.6% | 76.9% | 89.2% | 0.555 |
| Answer path, RRF with FTS-OR | 63.1% | 76.9% | 95.4% | 0.547 |
| Answer path, RRF with FTS-OR + `jinaai/jina-reranker-v2-base-multilingual` | 67.7% | 78.5% | 95.4% | 0.564 |

Reranker scores are cached per question and chunk, so these rows reuse the scores from the table above; see the note there for reranker latency.

## Recall@10 by category

| Strategy | docs | explain | injection | locate | structure |
|---|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 86.7% | 46.7% | 60.0% | 70.0% | 90.0% |
| Full-text search, every word (AND) | 20.0% | 6.7% | 0.0% | 15.0% | 20.0% |
| Full-text search, any content word (OR) | 93.3% | 100.0% | 60.0% | 80.0% | 60.0% |
| Hybrid RRF: vector + FTS-AND | 93.3% | 53.3% | 60.0% | 70.0% | 90.0% |
| Hybrid RRF: vector + FTS-OR | 93.3% | 80.0% | 80.0% | 75.0% | 100.0% |
| Hybrid RRF: vector + FTS-AND + cross-encoder `jinaai/jina-reranker-v2-base-multilingual` | 86.7% | 66.7% | 80.0% | 85.0% | 100.0% |
| Hybrid RRF: vector + FTS-OR + cross-encoder `jinaai/jina-reranker-v2-base-multilingual` | 93.3% | 93.3% | 80.0% | 85.0% | 100.0% |

Questions per category: docs 15, explain 15, injection 5, locate 20, structure 10.

Per-question ranks for every strategy are in the JSON file next to this one.
