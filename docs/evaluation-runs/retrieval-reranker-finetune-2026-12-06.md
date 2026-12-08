# Fine-tuned MiniLM-L6 reranker: first attempt (failed acceptance)

We fine-tuned the MiniLM-L6 cross-encoder on synthetic question → code pairs from 12 other Python repositories, following the [plan](../superpowers/plans/2026-12-06-reranker-finetune.md). On the held-out validation repositories it improved a lot. On Sherlock it ranks much worse than the base model and worse than no reranker at all. The model is not adopted. This report records what was done, what was measured, and why validation did not predict the test.

## Data

| | |
|---|---|
| Repositories | 10 train, 2 val ([training/repos.yaml](../../training/repos.yaml)); Sherlock, its derivatives and the golden set excluded |
| Indexed chunks | about 19,700, embedding cost about $0.12 |
| Questions | 6,368 from `gpt-6-luna`, 2 per sampled chunk (≤ 300 chunks per repo), **$0.17** |
| Rows | 5,472 train / 896 val, each with 1 positive and 7 hard negatives from the production candidate pool (hybrid RRF, any-word FTS, first 40) |
| Positive among the 40 candidates | 89% train / 92% val; ranked first by plain hybrid search for 40% / 41% |
| Questions that contain an identifier | 23% (golden set: 23%) |

## Training

`cross-encoder/ms-marco-MiniLM-L6-v2`, `BinaryCrossEntropyLoss` (pos_weight 7), lr 2e-5, batch 64, fp16, RTX 4070 Ti. Validation is MRR@10 over the positive and its 7 negatives, val repositories only.

| Model | Val MRR@10 | Training time |
|---|---:|---:|
| Base MiniLM-L6 | 0.698 | — |
| v1, 1 epoch | 0.859 | 1.7 min |
| **v2, 2 epochs (chosen on val)** | **0.876** | 3.2 min |

The ONNX export matches the PyTorch model to 5e-6 through the app's loader, `app.rerank.load_local_cross_encoder`.

## Sherlock (test set, one run on the chosen model)

Each row reranks the same 40 hybrid-search candidates (any-word FTS) for the 65 answerable questions. Raw output: [retrieval-reranker-finetune-2026-12-06-bench.md](retrieval-reranker-finetune-2026-12-06-bench.md) and its JSON file.

| Reranker | R@1 | R@3 | R@5 | R@10 | MRR | Hit@12, answer path |
|---|---:|---:|---:|---:|---:|---:|
| none | 40.0% | 60.0% | 75.4% | 84.6% | 0.548 | 95.4% |
| MiniLM-L6 base | 38.5% | 70.8% | 80.0% | 90.8% | 0.560 | 95.4% |
| bge-reranker-base ([12-05](retrieval-rerankers-2026-12-05.md)) | 40.0% | 70.8% | 86.2% | 90.8% | 0.577 | 92.3% |
| **MiniLM-L6 fine-tuned v2** | **16.9%** | 44.6% | 66.2% | 86.2% | **0.374** | 89.2% |

Every acceptance criterion fails: MRR, R@5 and R@1 are below the baseline, and Hit@12 drops from 95.4% to 89.2%. MRR and R@1 drop in every question category; *structure* R@1 falls from 40% to 0%. R@10 rises in two categories (injection 80% → 100%, locate 75% → 85%), so the model still finds the right chunks, but ranks them lower. The end-to-end run was not started, because the plan runs it only after the acceptance table passes.

**The pipeline is not the cause.** The untrained base model, exported and loaded the same way, gives exactly the published numbers on Sherlock (R@1 38.5%, R@5 80.0%, MRR 0.560). Batched and single-pair scores are identical.

**Latency** is unchanged: the architecture is the same, and the first uncached pass took 1.15 s p50 per question including SQL. Best-of-two timing was skipped because the model is not adopted.

## Why it failed, and why validation did not predict it

1. **Question style.** The prompt asked for one "where / which file" question per chunk. 46% of the training questions start with "Which file…" or "What file…"; none of the 65 golden questions do. The golden "where" questions are phrased "Where is X implemented / defined?". On Sherlock the tuned model picks file-level chunks for such questions; for example, `tox.ini` ranks first for 7 of 65 questions, including "Where is handling of the --timeout parameter implemented?".
2. **Validation shared the generator.** The val questions came from the same prompt and model as the training questions, so val MRR measured how well the reranker learned that generator's style, not how well it ranks real questions. Validation must look like the test, and synthetic validation alone cannot show that.
3. **Negatives that are right answers.** `pick_negatives` drops only chunks that overlap the positive's lines or repeat its text, as planned. For a "which file" question, though, any chunk of the same file is a correct answer. 60% of the training rows (3,302 of 5,472) have at least one negative from the positive's own file, including 1,496 of the 2,497 "Which/What file" rows. Since `rerank_text` starts with the path, the model was taught to score the right path low about as often as high. (Found in code review.)
4. **Small data, full fine-tune.** About 44k pairs over 2 epochs on a model pre-trained on MS MARCO; some loss of the general ranking skill is likely. This was not isolated in this run.

## What a second attempt needs (not done here)

- A validation set of human-written questions on non-Sherlock repositories, written like the golden set, so model selection can catch a regression like this one.
- Questions phrased the way users ask ("Where is X implemented?", "How does Y decide Z?"), with no "Which file" template, and no negatives from the positive's own file for file-level questions.
- A guard against forgetting: a lower learning rate or 1 epoch, and/or mixing in MS MARCO pairs.

Data, models and logs stay local (`.cache/reranker-data/`, `models/`, both git-ignored).
