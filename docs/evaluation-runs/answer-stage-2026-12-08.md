# Answer stage: run-to-run noise, failure review, prompt v4

Date: 2026-12-08. Repository: Sherlock at the pinned commit, golden set version 3 (80 questions). Answer model `gpt-6-luna`, embeddings `text-embedding-3-small`, prompt version 3, no reranker.

## Noise between identical runs

Retrieval does not change between runs: recall@12, MRR and every rank are identical. The answer stage does. Across three identical runs on 2026-12-06, citation support was 90.2%, 91.9% and 91.9%. Across three more on 2026-12-08 (series `6537f6f2`), it was 90.8%, 89.9% and 87.8%. The six-run mean is **90.4%**, against a gate of 90%. Four answerable questions switched between answering and abstaining.

So `python -m app.eval run` now runs a series of three and gates on its mean (see [evaluation.md](../evaluation.md)). The 2026-12-08 series failed the gate: citation support 89.5% and first-token p95 11.7 s. The latency came from the provider that day: the configuration and the answer code were the same as on 2026-12-06, when first-token p95 was 1.5–3.1 s.

## Why questions fail at the answer stage

The series listed 5 questions that failed in all three runs at the answer stage and 8 that failed in some. Reading the answers, citations and sent context sorted them into four groups:

| Group | Questions | What happens |
|---|---|---|
| Abstains with a partial answer | I05, S02; once each S01, S06, S10 | The answer starts with `INSUFFICIENT_EVIDENCE` though it states supported facts, so it counts as an abstention |
| Label too narrow | E12 | The answer cites `sites.py:161-181`, the code that applies exclusions; the label listed only `sherlock.py` |
| Key code not sent | E09, S02, E13 | One labelled range reached the model, the main one did not. Labelled ranges are alternatives, so the case counts as a generation failure |
| Weak answer | D09, D10, E04, I03, S10 | The answer cites code that writes a file and leaves out the flag asked about, repeats a sentence, or cites unrelated tests |

## Changes

- **E12 label** (kept): `sherlock_project/sites.py:161-181` added as a third accepted location. Golden set version 4.
- **Prompt v4** (reverted): told the model to answer the supported part of a question and abstain only when the sources contain nothing that answers it. The first run of its series (`4acd291e`) dropped abstention recall from 100% to **46.7%**. The model answered 8 of 15 unanswerable questions with something nearby (for "how many seconds will a search take" it gave the 60 s request timeout). Citation support fell to 81.8%, and S02 and I05 were answered with unsupported claims instead of abstaining. The series was stopped after one run and the rule reverted to version 3.

## Decision

Keep prompt version 3 and `gpt-6-luna`. The strict abstention rule is what holds abstention recall at 100%, and loosening it in general costs more than the two questions it was meant to fix. The remaining answer-stage losses are E09, S02 and E13, where the main code is not sent (a retrieval task), and weak answers from the model.
