# Retrieval comparison: vector vs FTS vs hybrid RRF vs cross-encoder rerank

Source `sherlock-project/sherlock@e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`, golden set v3: 65 answerable questions with 134 labelled line ranges over 310 indexed chunks. Generated 2026-12-05T22:23:11+00:00 by `python -m app.retrieval_bench`; no answer model is called.

**Recall@k** is the share of questions with at least one labelled range in the top k chunks (labelled ranges are alternatives; this is the rule behind `recall_at_12` in `app.eval`). **Coverage@10** is the share of all labelled ranges in the top 10. Latency is per question on a laptop CPU, including the SQL searches; the question embedding is cached and excluded.

## Ranking only

| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | Cov@10 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 24.6% | 49.2% | 53.8% | 70.8% | 84.6% | 0.398 | 51.9% | 62 |
| Full-text search, every word (AND) | 7.7% | 13.8% | 13.8% | 13.8% | 13.8% | 0.106 | 11.3% | 2 |
| Full-text search, any content word (OR) | 32.3% | 60.0% | 75.4% | 83.1% | 87.7% | 0.499 | 68.3% | 20 |
| Hybrid RRF: vector + FTS-AND | 26.2% | 52.3% | 60.0% | 73.8% | 84.6% | 0.419 | 57.1% | 64 |
| Hybrid RRF: vector + FTS-OR | 40.0% | 60.0% | 75.4% | 84.6% | 95.4% | 0.548 | 65.6% | 82 |
| Hybrid RRF: vector + FTS-AND + cross-encoder `Xenova/ms-marco-MiniLM-L-12-v2` | 40.0% | 66.2% | 75.4% | 83.1% | 92.3% | 0.557 | 69.0% | see note |
| **Hybrid RRF: vector + FTS-OR + cross-encoder `Xenova/ms-marco-MiniLM-L-12-v2`** | 38.5% | 64.6% | 76.9% | 86.2% | 95.4% | 0.557 | 69.9% | see note |

Rerankers rescore the first 40 fused candidates; at least one labelled range is among them for 93.8% of questions, which caps what any reranker can reach. Reranker scores are cached per question and chunk, so a second reranked list reuses most of them; time rerankers on their own instead (best of two uncached runs on 40 candidates: MiniLM-L6 1.15 s median, 1.27 s p95, on the laptop CPU used here).

## Full answer path

The real `retrieve()` adds the README opening, loop context and per-file limits, then packs at most 12 spans. Only those sent spans count here.

| Retrieval in the answer path | Hit@3 | Hit@5 | Hit@12 (sent) | MRR |
|---|---:|---:|---:|---:|
| Answer path, RRF with FTS-AND | 55.4% | 63.1% | 83.1% | 0.407 |
| Answer path, RRF with FTS-AND + `Xenova/ms-marco-MiniLM-L-12-v2` | 67.7% | 75.4% | 89.2% | 0.547 |
| Answer path, RRF with FTS-OR | 63.1% | 76.9% | 95.4% | 0.547 |
| Answer path, RRF with FTS-OR + `Xenova/ms-marco-MiniLM-L-12-v2` | 66.2% | 75.4% | 92.3% | 0.546 |

Reranker scores are cached per question and chunk, so these rows reuse the scores from the table above; see the note there for reranker latency.

## Recall@10 by category

| Strategy | docs | explain | injection | locate | structure |
|---|---:|---:|---:|---:|---:|
| Vector (pgvector cosine) | 86.7% | 46.7% | 60.0% | 70.0% | 90.0% |
| Full-text search, every word (AND) | 20.0% | 6.7% | 0.0% | 15.0% | 20.0% |
| Full-text search, any content word (OR) | 93.3% | 100.0% | 60.0% | 80.0% | 60.0% |
| Hybrid RRF: vector + FTS-AND | 93.3% | 53.3% | 60.0% | 70.0% | 90.0% |
| Hybrid RRF: vector + FTS-OR | 93.3% | 80.0% | 80.0% | 75.0% | 100.0% |
| Hybrid RRF: vector + FTS-AND + cross-encoder `Xenova/ms-marco-MiniLM-L-12-v2` | 86.7% | 66.7% | 80.0% | 85.0% | 100.0% |
| Hybrid RRF: vector + FTS-OR + cross-encoder `Xenova/ms-marco-MiniLM-L-12-v2` | 93.3% | 80.0% | 60.0% | 85.0% | 100.0% |

Questions per category: docs 15, explain 15, injection 5, locate 20, structure 10.

Per-question ranks for every strategy are in the JSON file next to this one.
