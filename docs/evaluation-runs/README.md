# Evaluation runs

Write-ups of benchmark runs on [`sherlock-project/sherlock@e40a45e`](https://github.com/sherlock-project/sherlock/tree/e40a45ec2a074b90703b3b4b842c8a3adbd6ada3) with the [80-question golden set](../../app/golden.yaml), oldest first. From 2026-12-09 the golden set has 200 questions on four repositories, and the numbers are means across all four. Each `.md` file has a `.json` file next to it with the raw per-question results, the configuration and the file hashes. How the metrics are scored is described in [evaluation.md](../evaluation.md).

| Date | Write-up | What changed | Hit@12 | Citation support | Gate |
|---|---|---|---:|---:|---|
| 2026-11-21 | [First full run](sherlock-2026-11-21.md) | Baseline | 83.1% | 73.9% (old scoring) | failed |
| 2026-11-21 | [Citation audit](sherlock-linked-lines-full.md) | Stricter scoring: each cited group must be fully supported by the lines it links | 83.1% | 58.7% | failed |
| 2026-11-21 | [L13 fix, preflight](sherlock-post-L13.md) | Retrieval fix for loop context; frozen conditions before the run | — | — | — |
| 2026-11-21 | [After the L13 fix](sherlock-0b00053e-ecbe-459a-a8f9-850a38fcdbe4.md) | Full run with the fix | 83.1% | 57.8% | failed |
| 2026-11-29 | runs `aa699872`, `3a5fb16e` (in the README) | Claim check: unsupported claims are shortened or removed before the answer is shown | 83.1% | 93.6% · 93.9% | **passed** |
| 2026-11-30 | [Cross-encoder comparison](retrieval-comparison-rerankers.md) | MiniLM-L6, jina-turbo and bge-reranker-v2-m3 on the old hybrid search; retrieval only | 89.2% with MiniLM | — | — |
| 2026-11-30 | [Retrieval comparison](retrieval-comparison.md) | Full-text search matches any content word, not every word | **95.4%** | 90.2% · 91.9% (E2E runs `4f13f966`, `9b597720`) | **passed** |
| 2026-12-05 | [Off-the-shelf rerankers](retrieval-rerankers-2026-12-05.md) | MiniLM-L12, bge-reranker-base and jina-reranker-v2 on the current hybrid search; retrieval only. Best: bge-base, MRR 0.577 at ~5.6 s | 92.3–95.4% | — | — |
| 2026-12-06 | [Fine-tuned MiniLM-L6, attempt 1](retrieval-reranker-finetune-2026-12-06.md) | MiniLM-L6 fine-tuned on 5,472 synthetic questions from 10 other repos. Val MRR 0.698 → 0.876, but Sherlock MRR 0.560 → 0.374: synthetic questions did not match real ones. Not adopted | 89.2% | — | — |
| 2026-12-07 | [Reranker check, misses, larger embeddings](retrieval-misses-and-embeddings-2026-12-07.md) | MiniLM rerank does not improve answers. `text-embedding-3-large` lifts Hit@12 to 98.5% and MRR to 0.603, but passes the citation gate in 1 of 5 runs (small: 3 of 3). Not adopted | 95.4% (small) · 98.5% (large) | 88.8% mean (large, 5 runs) | small: passed |
| 2026-12-08 | [Answer stage](answer-stage-2026-12-08.md) | Gate on the mean of 3 runs. Review of answer-stage failures. Prompt v4 (answer partly instead of abstaining) dropped abstention recall to 46.7% and was reverted | 95.4% | 89.5% (series mean; 6-run mean 90.4%) | failed (citation support, provider latency) |
| 2026-12-09 | [Four repositories, docs limit](doc-quota-2026-12-09.md) | 200 questions on four repositories; documentation and tests take at most 4 of 12 spans | 80.0% → **85.4%** | 93.5% → 92.3% (series means) | **passed** |
| 2026-12-09 | [Code descriptions](code-descriptions-2026-12-09.md) | The answer model writes a plain-language description of each code chunk at index time; code and description vectors are fused in search. Series of 2 runs | 85.4% → **89.7%** | 92.3% → 92.9% (series means) | **passed** |
| 2026-12-09 | [Abstention and injection on all repositories](abstention-all-repos-2026-12-09.md) | 18 unanswerable and injection questions on the three added repositories (218 in all). Text after the last citation is removed by the claim check. One run | 89.5% | 93.1% (one run) | **passed** |
| 2026-12-09 | [Answer-stage failures](answer-failures-2026-12-09.md) | Series of 3 on 218 questions: false-positive abstention 7.5%. Review of answer-stage failures; 4 alternative labels (golden set version 8); a planted claim rejected in the same sentence is not a leak. One run | 89.5% | 91.4% (one run) | **passed** |
| 2026-12-09 | [Fusion constant](rrf-k-2026-12-09.md) | RRF k 60 → 10: a top hit in one search outranks middling hits in both. theHarvester Hit@12 76.2% → 88.1%, citation hit 78.5% → 84.3%, false abstentions 8.9% → 3.1%. One run | 89.5% → **93.2%** | 91.4% → 91.4% (one run each) | **passed** |

The retrieval reports come from `python -m app.retrieval_bench` and do not call the answer model. The end-to-end runs come from `python -m app.eval run`.
