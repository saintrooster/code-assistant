# Off-the-shelf rerankers on the current hybrid search: MiniLM-L12, bge-base, jina-v2

The question: does a larger off-the-shelf cross-encoder rank Sherlock code better than the MiniLM-L6 we already have, at a latency we can afford on a laptop CPU? This run tests three models that were configured in [app/rerank.py](../../app/rerank.py) but never benchmarked. Each model ran on its own, one after another, so no two models shared the CPU.

Source `sherlock-project/sherlock@e40a45e`, golden set v3: 65 answerable questions, 310 indexed chunks. Each reranker rescores the first 40 candidates of the default hybrid search (vector + any-word full-text, fused with RRF). Generated 2026-12-05 by `python -m app.retrieval_bench --rerankers <name>`; no answer model is called.

## Result

| Reranker | Model | Params | R@1 | R@3 | R@5 | R@10 | MRR | Rerank latency p50 · p95 | Hit@12, answer path |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | — | — | 40.0% | 60.0% | 75.4% | 84.6% | 0.548 | — | 95.4% |
| MiniLM-L6 (from [11-30](retrieval-comparison.md)) | `Xenova/ms-marco-MiniLM-L-6-v2` | ~22M | 38.5% | 70.8% | 80.0% | 90.8% | 0.560 | 1.15 s · 1.27 s | 95.4% |
| MiniLM-L12 | `Xenova/ms-marco-MiniLM-L-12-v2` | ~33M | 38.5% | 64.6% | 76.9% | 86.2% | 0.557 | 2.1 s · 2.4 s | 92.3% |
| bge-base | `BAAI/bge-reranker-base` | ~278M | 40.0% | 70.8% | **86.2%** | 90.8% | **0.577** | 5.6 s · 7.3 s | 92.3% |
| jina-v2 | `jinaai/jina-reranker-v2-base-multilingual` | ~278M | 38.5% | 64.6% | 75.4% | 90.8% | 0.558 | 11.7 s · 15.1 s | 95.4% |

Raw reports: [MiniLM-L12](retrieval-rerankers-2026-12-05-minilm-l12.md) · [bge-base](retrieval-rerankers-2026-12-05-bge-base.md) · [jina-v2](retrieval-rerankers-2026-12-05-jina-v2.md), each with a JSON file of per-question ranks.

**Latency.** The new models are timed on each run's first reranked list, while the score cache is still empty: a single pass over 40 candidates per question, including about 65 ms of SQL. The MiniLM-L6 figure is the best of two uncached runs from 2026-11-30. The raw reports print "see note" in the latency column for the reranked rows, because their second list reuses cached scores.

## Findings

1. **No model moves R@1.** Every reranker puts a labelled range first for 38–40% of questions, the same as plain hybrid search.
2. **bge-base is the best on quality, by a small margin.** It reaches MRR 0.577 against 0.560 for MiniLM-L6 and R@5 86.2% against 80.0%, at about 5 times the latency.
3. **More layers do not help.** MiniLM-L12 is twice as slow as L6 and no better.
4. **jina-v2 is not worth its cost here.** It ranks at the level of MiniLM-L6 and runs about 10 times slower. Like MiniLM-L6, it keeps Hit@12 at 95.4%; MiniLM-L12 and bge-base lower it to 92.3%.
5. **bge-base depends on the candidate pool.** On the older every-word hybrid search, the same model reaches R@1 47.7% and MRR 0.613, see the raw report. The candidates were not inspected. One possible reason is that the any-word pool holds more chunks that share words with the question without answering it.

## Conclusion

On this CPU, swapping in a larger off-the-shelf model gives at most a small quality gain at a large latency cost. All of these models were trained on web text, not code. The next step is to fine-tune MiniLM-L6 on question–code pairs and compare it against this table: [reranker fine-tuning plan](../superpowers/plans/2026-12-06-reranker-finetune.md).
