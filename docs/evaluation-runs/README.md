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
| 2026-12-08 | [Answer stage](answer-stage-2026-12-08.md) | Gate on the mean of 3 runs. Review of answer-stage failures. Prompt v4 (answer partly instead of abstaining) dropped abstention recall to 46.7% and was reverted | 95.4% | 89.5% (series mean; 6-run mean 90.4%) | failed (citation support, provider latency) |
| 2026-12-09 | [Four repositories, docs limit](doc-quota-2026-12-09.md) | 200 questions on four repositories; documentation and tests take at most 4 of 12 spans | 80.0% → **85.4%** | 93.5% → 92.3% (series means) | **passed** |

The retrieval reports come from `python -m app.retrieval_bench` and do not call the answer model. The end-to-end runs come from `python -m app.eval run`.
