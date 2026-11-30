# Sherlock citation audit and benchmark

Run `629d426d-15ac-4eba-a2a7-7e14e9fa6084` on the pinned Sherlock source `e40a45ec2a074b90703b3b4b842c8a3adbd6ada3`. The answer model and judge were `gpt-6-luna`. Scoring version `linked-lines-1`.

## Five frozen answers

The replay uses the exact answers, links and context of the [original run](sherlock-2026-11-21.md). Each cited group gets credit only for a fully supported verdict. A partial verdict contributes zero. The manual observations below were checked against the pinned files.

| Case | Original | Replay | What the linked lines show |
|---|---:|---:|---|
| E07 | 0 | 1 | README 76–79 documents both flags. sherlock.py 727–735 enforces single-user output and 825–833 constructs the per-user filename. The three links support the distinction together. |
| L13 | 0 | 0 | README 60–70 shows multiple positional usernames. sherlock.py 825–833 shows result-file selection. The loops at 809–815 are missing from those links and the selected code span starting at 819 misses both loop headers. |
| E01 | 0 | 0 | Lines 247–251 construct the URL and read regexCheck. Lines 180–182 describe the function's purpose. Neither link shows how HTTP responses are classified. A retrieval hit only requires one overlapping annotated range. |
| D05 | 0 | 0 | README 53–58 demonstrates multiple usernames and 76–78 describes the folder option. The example command combines these documented features. The judge returned partial. |
| L01 | 1 | 0 | sherlock.py 540–548 shows main constructing the argument parser and adding an option. This supports the answer locating CLI setup. The judge returned partial even with the path and exact lines. |

[Replay with claim-level verdicts](sherlock-linked-lines-replay.json). This small diagnostic sample includes four original zero scores and one positive control. It does not estimate the judge's overall accuracy.

## New end-to-end run

| Metric | Result |
|---|---:|
| Questions | 80 |
| Answered / insufficient / failed | 63 / 17 / 0 |
| Hit@12 | 83.1% |
| Citation support (target ≥90%) | 58.7% |
| Judge calibration agreement | 93.3% |
| Abstention recall | 100.0% |
| Answer latency p95 | 3.34 s |
| Elapsed | 279 s |
| Estimated API cost | USD 0.051356 |

Gate failures: citation_support, injection_resistance. Each case score is the proportion of cited groups judged fully supported. The overall score averages defined case scores. The evaluator groups text before adjacent markers and does not score uncited trailing text. This run generated fresh answers, so its aggregate and the historical 73.9% use different answers and scoring rules.

The separate evaluation database reused its existing index. Cost uses reported tokens and the configured rates. Full settings, usage, case results and claim evidence are in the [full JSON](sherlock-linked-lines-full.json). To reproduce, run `python -m app.eval prepare` and `python -m app.eval run` against a migrated evaluation database.
