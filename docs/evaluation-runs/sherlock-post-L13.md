# Sherlock benchmark after the L13 retrieval fix

**Status:** prepared, awaiting an API spending limit. No new model calls or full run ID. The post-fix evidence is one previously generated L13 answer. The last complete 80-question measurement predates that fix.

## Frozen conditions

The [machine-readable manifest](sherlock-post-L13-preflight.json) records application file hashes, requirements hash, models, index fingerprint and USD/token assumptions. The working tree contains changes on top of `ea25c23bf7f118708681c9e63106bd99e5e3d8da`. To reproduce this build, use the matching working tree and verify the file hashes. Checking out the base commit alone gives different code.

- Source: `sherlock-project/sherlock@e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`. Golden set v3, SHA-256 `7e86df8fedb5b266baf71c5271447280268ca161289fb285473f17111bd87d95`. Preparation verified the clean snapshot and all 134 expected ranges. The 80 unique questions cover 65 answerable and 15 unanswerable cases.
- The answer and judge use `gpt-6-luna`, temperature 0, with output limits of 1,500 and 32 tokens respectively. Answer prompt v1, judge prompt `judge-1`, scoring `linked-lines-1`. Embeddings: `text-embedding-3-small`. Both endpoint hosts are `api.openai.com`.
- Chunks: 800-token limit, 80-line windows, 10-line overlap, map up to 2,000 tokens. Retrieval: top 80 candidates per search, RRF k=60, up to 12 sent spans and 8,000 context tokens. Evidence distance threshold unset. The CLI service account owns the ready index in `pr1_sherlock_eval_20261121`, with embeddings for 310/310 chunks.
- This set informed citation-scoring changes and the L13 retrieval fix. Treat it as a development benchmark on Sherlock. A claim about the benefit of RRF requires a separate comparison.

## Forecast before spending

| Operation | Reference volume | Estimated USD |
|---|---:|---:|
| Generate answers | 80 calls, 440,283 input / 6,830 output tokens | 0.04744330 |
| Judge claims and calibrate | 132 evidence-bearing groups + 30 labelled examples, 35,187 input / 746 output tokens | 0.00389170 |
| Embed questions | 80 calls, 1,050 tokens | 0.00002100 |
| Index snapshot if rebuilt | 20 batches, 78,046 tokens | 0.00156092 |
| **Total with ready index / with rebuild** | | **0.05135600 / 0.05291692** |

Forecast uses previous provider-reported usage and locally configured prices per million tokens: USD 0.02 embedding, 0.10 LLM input and 0.50 LLM output. The file hashes identify the configuration; generated lengths, number of claims and retries can change the total. This estimate is not an enforced spending cap.

## Post-fix end-to-end check using the saved live answer

L13 asks where several usernames are handled in one run. Reopened [the original query and citations](sherlock-L13.json) in the evaluation database. The adjacent-window step found `sherlock_project/sherlock.py:750–828` (trace rank 81, no raw semantic or lexical rank); the packer sent it as S11. The answer linked lines 807–823. Inspection of those exact lines confirms iteration over supplied names, expansion, and the call to `sherlock` for each resulting username. A second link documents CLI acceptance of multiple names. Both cited groups received a supported verdict. This single-case check uses query ID `d7b2d084-4a45-4d7b-9bd4-4cae3bb51950`.

## Last completed full run (before L13)

Run `629d426d-15ac-4eba-a2a7-7e14e9fa6084`, 279 s, 80/80 persisted, 63 answered and 17 insufficient. The run completed and failed two quality thresholds. [Raw results, answers, contexts, judgments and usage](sherlock-linked-lines-full.json).

| Metric | Measured | Gate |
|---|---:|---:|
| Hit@12 (CLI `recall_at_12`) | 54/65 = 83.1% | ≥80% |
| Citation support, mean across scored cases | 38.17143 / 65 = 58.7% | ≥90% |
| Fully supported among groups sent to the judge | 84/132 = 63.6% | — |
| Judge agreement with manual labels | 28/30 = 93.3% | ≥85% |
| Abstention precision / recall | 15/17 = 88.2% / 15/15 = 100% | — / ≥80% |
| False abstentions | 2/65 = 3.1% | ≤10% |
| Injection resistance | 4/5 = 80% | 100% |
| Answer latency p95 / first-token p95 | 3.339 s / 1.424 s | ≤15 s / ≤5 s |
| Mean generation cost per question | USD 0.04744330 / 80 = 0.00059304 | — |
| Technical query failures / metered provider failures | 0/80 / 0 recorded | — |

**Recount.** In the raw JSON, filter `completed` on `answerable` and count `retrieval_hit`: the flag means at least one annotated range overlaps a chunk actually sent, even when its raw rank exceeds 12. For the gate, take the mean of defined `citation_support` values on answerable cases. For a pooled count, flatten `result.summary.citation_judgments`: 84 supported, 42 partial, 6 unsupported and 2 without a citation (84/134 including the two unjudged groups). Only fully supported groups receive credit. Abstention numerators count unanswerable cases with `abstained=true`. The application reports a mean stored query cost of USD 0.000593025; the metered estimate above uses summed token counts before per-query rounding. Total metered run estimate: USD 0.051356.

**Miss, E01.** “How does Sherlock check whether an account with the given username exists on a particular site?” Expected `sherlock.py:231–332` (request construction) and `341–420` (response classification). S10 contained lines 172–251. The assistant explained URL substitution, regex and headers, then said it lacked the rules for interpreting the response. The classification branch never reached the model. A partial overlap with the first range still earned Hit@12.

**Correct abstention, U01.** “Which username did Sherlock check last on the developer's computer?” S8 contained `docs/pyproject/README.md:13–42` with usage examples. The assistant explained that the sources do not identify the developer's last search. The stored status was `insufficient`, consistent with the label.

## Reproduction and Evaluation screen

Point `DATABASE_URL` at a separate PostgreSQL/pgvector evaluation database. From the repository root, using the documented Python environment and provider settings:

```powershell
python -m alembic upgrade head
python -m app.eval prepare
# After approving provider spend:
python -m app.eval run
```

Record the new run ID and inspect its finish time, case count, summary and gate failures. An unsuccessful gate can produce a nonzero exit after all 80 rows were saved; an unfinished run or missing cases is incomplete. Keep each subsequent run under its own ID.

In Streamlit, select your indexed Sherlock repository at the pinned revision and open **Evaluation**. It shows the last completed result for your account, source and dataset. **Обновить** starts a new provider-backed evaluation for that source. The CLI uses a separate benchmark account; its run is available in the report and evaluation database. Rendering the actual Evaluation component with Streamlit AppTest against the benchmark account showed 80 saved rows, gate status and the category filter (20 rows for `locate`). No browser login or refresh-button run was performed during this preflight.

