# Code-tuned MiniLM-L6 Reranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune the MiniLM-L6 cross-encoder on question → code-chunk pairs from other Python repositories, so that it ranks Sherlock code better than every off-the-shelf reranker we measured, while staying at MiniLM-L6 speed on the CPU.

**Architecture:** The app venv indexes about 12 pinned training repositories with the existing indexing path. An LLM writes questions for sampled chunks. For each question, the production hybrid search (vector + any-word FTS, RRF, first 40) supplies hard negatives. The result is JSONL with train/val split by repository. A separate training venv fine-tunes `cross-encoder/ms-marco-MiniLM-L6-v2` on the GPU and exports ONNX into `models/`. `app/rerank.py` learns to load a local ONNX directory, so `RETRIEVAL_RERANKER=models/<dir>` and `python -m app.retrieval_bench --rerankers models/<dir>` work unchanged.

**Tech Stack:** App: Python 3.14, SQLAlchemy/pgvector, ONNX Runtime + `tokenizers` (already present through fastembed 0.9.1), the existing `LLM`/`Embedder`. Training: separate Python 3.13 venv, PyTorch CUDA (RTX 4070 Ti, 12 GB), sentence-transformers ≥ 4.1 (`CrossEncoderTrainer`), `optimum[onnxruntime]` for export.

**Spec:** [docs/evaluation-runs/retrieval-rerankers-2026-12-05.md](../../evaluation-runs/retrieval-rerankers-2026-12-05.md) is the baseline, and this plan's Goal and Acceptance sections are the requirements.

## Acceptance (measured on Sherlock, default hybrid search, 40 candidates)

| Metric | Must beat | Source |
|---|---|---|
| MRR | > 0.577 | bge-base |
| R@5 | > 86.2% | bge-base |
| R@1 | > 40.0% | no reranker; no model has moved it |
| Rerank latency p50, best of two uncached runs | ≤ 1.5 s | MiniLM-L6 is 1.15 s |
| Hit@12 on the answer path (`pipeline-any+…`) | ≥ 95.4% | no reranker |

The reranker becomes the default only if two end-to-end runs (`python -m app.eval run`) also pass the release gate.

## Global Constraints

- Sherlock is test data only. No repository whose origin contains `sherlock` (case-insensitive), and not `soxoj/maigret` (a Sherlock derivative), may be a training or validation repo. Nothing from `app/golden.yaml` is used in training data or in model selection.
- Model selection (epochs, learning rate, checkpoint) uses the **val** repositories only. The Sherlock bench runs once, on the chosen model. If a second Sherlock run follows a change, report both runs.
- Training text equals inference text: every document string comes from `app.rerank.rerank_text(chunk)`, and the tokenizer max length is 512.
- Negatives come from the production candidate pool: `_semantic` + `_lexical(..., match="any")`, fused by `_merge` with `settings.retrieval_rrf_k`, `top_k = settings.retrieval_top_k` (80), the first 40 kept.
- Base checkpoint: `cross-encoder/ms-marco-MiniLM-L6-v2` (the PyTorch weights behind `Xenova/ms-marco-MiniLM-L-6-v2`).
- `requirements.txt` gains no torch or sentence-transformers. Training dependencies go in `training/requirements-train.txt`, installed into `.venv-train` (Python 3.13).
- `models/` and `eval/train-repos/` are git-ignored. The model is not uploaded anywhere (HuggingFace etc.) without the user's explicit decision.
- LLM spend on question generation: ≤ $2. At `gpt-6-luna` prices ($0.10 / $0.50 per M tokens), 12 repos × ≤ 300 chunks is about 3,600 calls of ~800 tokens, which comes to well under $1. Stop and report if the running cost passes $2.

## Review Focus

1. **False negatives:** a chunk in the pool that also answers the question (a README section restating a function, a duplicated helper) is labelled negative, so the model learns to push down right answers. `pick_negatives` must drop chunks that overlap the positive's lines in the same file and chunks whose text equals the positive's. This is tested in Task 4.
2. **Questions that name the code:** if every question contains the exact function name, the model learns string matching, which FTS already does. The prompt allows at most one of the two questions to name the symbol, and the data report prints the share of questions that contain the chunk's symbol name. `mentions_symbol` is tested in Task 3.
3. **Malformed LLM output** (code fences, prose, an empty array, more than two items, non-strings) skips the chunk without stopping the run, and a re-run resumes from the JSONL. Tested in Task 3.
4. **A missing or partial model directory** (no `tokenizer.json`, no `model.onnx`) raises `RerankerError` with the path, not a raw ONNX/IO exception. Tested in Task 1.
5. **Long pairs:** a question plus a 2,000-character chunk exceeds 512 tokens and must be truncated, not fail, the same way at training and at inference. Tested in Task 1 (truncation is configured) and checked by the parity step in Task 5.

---

### Task 1: Load a local ONNX cross-encoder

**Files:**
- Modify: `app/rerank.py` (`cross_encoder`, new `LocalCrossEncoder`, `load_local_cross_encoder`)
- Modify: `app/settings.py:71-73` (comment: a directory path is also accepted)
- Modify: `.gitignore` (add `/models/`)
- Test: `tests/test_rerank.py`

**Interfaces:**
- Produces: `LocalCrossEncoder(tokenizer, session, batch_size: int = 16)`, callable as `Scorer` `(query: str, documents: list[str]) -> list[float]`; `load_local_cross_encoder(path: Path) -> LocalCrossEncoder`; `cross_encoder(name)` returns a memoized local scorer when `Path(name)` is a directory, and otherwise keeps the fastembed path.
- Model directory layout (Task 5 writes it): `model.onnx`, `tokenizer.json` at the directory root.

- [ ] **Step 1: Write the failing tests**

```python
def test_local_encoder_feeds_only_declared_inputs_and_flattens_logits():
    # fake tokenizer returns encodings with ids/attention_mask/type_ids;
    # fake session declares inputs ["input_ids", "attention_mask"] and returns [[[1.5], [-0.5]]]
    scorer = LocalCrossEncoder(fake_tokenizer, fake_session)
    assert scorer("q", ["a", "b"]) == [1.5, -0.5]
    assert set(fake_session.last_feed) == {"input_ids", "attention_mask"}
    assert fake_tokenizer.pairs == [("q", "a"), ("q", "b")]


def test_local_encoder_batches_by_batch_size():
    scorer = LocalCrossEncoder(fake_tokenizer, fake_session, batch_size=2)
    assert len(scorer("q", ["a", "b", "c"])) == 3
    assert fake_session.calls == 2


def test_load_local_requires_model_and_tokenizer(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"")
    with pytest.raises(RerankerError, match="tokenizer.json"):
        load_local_cross_encoder(tmp_path)


def test_load_local_sets_truncation_to_512(tmp_path, monkeypatch):
    # monkeypatch tokenizers.Tokenizer.from_file and onnxruntime.InferenceSession
    load_local_cross_encoder(tmp_path)
    assert recorded_truncation["max_length"] == 512


def test_cross_encoder_uses_local_loader_for_a_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        app.rerank, "load_local_cross_encoder", lambda p: lambda q, d: [0.0] * len(d)
    )
    assert app.rerank.cross_encoder(str(tmp_path))("q", ["x"]) == [0.0]
```

- [ ] **Step 2: Run them and see them fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_rerank.py -k local -v`
Expected: FAIL, `ImportError: cannot import name 'LocalCrossEncoder'`

- [ ] **Step 3: Implement**

In `app/rerank.py`, `load_local_cross_encoder(path)` checks both files and raises `RerankerError(f"{path} has no {missing}")`. It then builds `tokenizers.Tokenizer.from_file(...)` with `enable_truncation(max_length=512)` and `enable_padding()`, plus `onnxruntime.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"])`. `LocalCrossEncoder.__call__` runs `encode_batch(list of (query, doc) tuples)` per batch, passes only the input names the session declares (`input_ids`, `attention_mask`, `token_type_ids` as int64 numpy arrays), and returns `float(row[0])` of the first output. `cross_encoder(name)`: if `Path(name).is_dir()`, return `memoized(load_local_cross_encoder(Path(name)))`. Keep `lru_cache`.

- [ ] **Step 4: Run the tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_rerank.py -v`
Expected: all PASS, including the existing tests.

- [ ] **Step 5: Commit**

```bash
git add app/rerank.py app/settings.py .gitignore tests/test_rerank.py
git commit -m "feat(rerank): load a fine-tuned cross-encoder from a local ONNX directory"
```

### Task 2: Training repositories: list, checkout, index

**Files:**
- Create: `training/repos.yaml`
- Create: `app/reranker_data.py` (this task: repo list, `fetch` and `index` subcommands)
- Modify: `app/eval.py:606-625` (extract `checkout_snapshot`; `prepare_snapshot` calls it)
- Modify: `.gitignore` (add `/eval/train-repos/`)
- Test: `tests/test_reranker_data.py`, existing `tests/test_eval.py` snapshot tests

**Interfaces:**
- Consumes: `SourceSpec`, `verify_snapshot`, `_reuse`, `_index_source`, `index_fingerprint` from `app.eval`.
- Produces:
  - `class TrainingRepo(BaseModel): name: str; origin: str; commit: str; split: Literal["train", "val"]`
  - `load_training_repos(path: Path = TRAINING_REPOS) -> list[TrainingRepo]`, where `TRAINING_REPOS = REPO_ROOT / "training" / "repos.yaml"`
  - `to_source_spec(repo: TrainingRepo) -> SourceSpec` with `kind="fixture"` and `root=f"eval/train-repos/{repo.name}"`
  - `checkout_snapshot(spec: SourceSpec, dest: Path) -> Path` in `app/eval.py`: the clone/verify body of today's `prepare_snapshot`, without golden range checks
  - `index_repos(session_factory, settings, embedder, repos) -> dict[str, uuid.UUID]`: repo name → ready source id, reusing an existing index through `_reuse`
  - CLI: `python -m app.reranker_data fetch` and `python -m app.reranker_data index`

- [ ] **Step 1: Write the failing tests**

```python
def test_rejects_sherlock_and_derivatives(tmp_path):
    for origin in (
        "sherlock-project/sherlock",
        "someone/Sherlock-fork",
        "soxoj/maigret",
    ):
        path = write_repos(
            tmp_path, [repo(origin=origin)] + [repo(name="v", split="val")]
        )
        with pytest.raises(ValueError, match="test data"):
            load_training_repos(path)


def test_rejects_duplicate_names_and_requires_both_splits(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        load_training_repos(
            write_repos(tmp_path, [repo(name="a"), repo(name="a", split="val")])
        )
    with pytest.raises(ValueError, match="val"):
        load_training_repos(write_repos(tmp_path, [repo(name="a")]))


def test_source_spec_points_into_train_repos():
    spec = to_source_spec(
        TrainingRepo(
            name="click", origin="pallets/click", commit="c" * 40, split="train"
        )
    )
    assert (spec.root, spec.kind, spec.origin) == (
        "eval/train-repos/click",
        "fixture",
        "pallets/click",
    )


def test_shipped_repo_list_is_valid():
    repos = load_training_repos()
    assert {r.split for r in repos} == {"train", "val"}
    assert all(len(r.commit) == 40 for r in repos)
```

- [ ] **Step 2: Run them and see them fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py -v`
Expected: FAIL, `ModuleNotFoundError: app.reranker_data`

- [ ] **Step 3: Write `training/repos.yaml`**

Ten train and two val Python projects of Sherlock-like size and style: CLIs and small libraries with a README. Suggested train set: `httpie/cli`, `pallets/click`, `tqdm/tqdm`, `theskumar/python-dotenv`, `pypa/pipx`, `simonw/sqlite-utils`, `cookiecutter/cookiecutter`, `jazzband/pip-tools`, `python-poetry/cleo`, `Textualize/rich`. Suggested val set: `simonw/llm`, `pypa/twine`. Pin each with `git ls-remote https://github.com/<origin> HEAD` and write the 40-character SHA. If a repo fails the scanner's size limits in Step 6, replace it with another CLI project and note the swap in the commit message.

- [ ] **Step 4: Implement** `load_training_repos` (pydantic validation and the three rules from the tests), `to_source_spec`, `checkout_snapshot` (moved from `prepare_snapshot` unchanged), `index_repos`, and the `fetch` / `index` subcommands. `index` builds `Settings()`, `Embedder(settings)` and a session factory exactly as `app.retrieval_bench.main` does.

- [ ] **Step 5: Run the tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py tests/test_eval.py -v`
Expected: PASS, including `test_snapshot_conflict_preserves_files` and `test_prepare_checks_pin_and_labels_on_every_call`.

- [ ] **Step 6: Fetch and index for real** (eval DB, keys from `.env` as in the bench)

Run: `python -m app.reranker_data fetch` and then `python -m app.reranker_data index`
Expected: one ready source per repo printed with its chunk count; a second `index` run prints "reused" for all 12 and makes no embedding calls.

- [ ] **Step 7: Commit**

```bash
git add training/repos.yaml app/reranker_data.py app/eval.py .gitignore tests/test_reranker_data.py
git commit -m "feat(reranker-data): pin and index training repositories"
```

### Task 3: Generate questions for sampled chunks

**Files:**
- Modify: `app/reranker_data.py` (add the `questions` subcommand)
- Test: `tests/test_reranker_data.py`

**Interfaces:**
- Consumes: `index_repos` from Task 2; `LLM` / `FakeLLM` from `app.providers`; `rerank_text` from `app.rerank`.
- Produces:
  - `eligible_chunks(chunks: Sequence[CodeChunk], limit: int = 300, seed: int = 0) -> list[CodeChunk]`
  - `question_prompt(chunk) -> str`
  - `parse_questions(text: str, limit: int = 2) -> list[str]`
  - `mentions_symbol(question: str, chunk) -> bool`
  - `generate_questions(llm, repo_name: str, chunks, out: Path, max_output_tokens: int = 300) -> int` appends JSONL rows `{"repo", "chunk_id", "question"}` and returns the rows written
  - Output file: `.cache/reranker-data/questions.jsonl`

- [ ] **Step 1: Write the failing tests**

```python
def test_eligible_chunks_drop_tests_and_tiny_chunks_and_are_deterministic():
    chunks = [
        chunk(path="tests/test_x.py"),
        chunk(path="pkg/x_test.py"),
        chunk(path="pkg/a.py", text="x = 1\n"),
        *[chunk(path=f"pkg/m{i}.py") for i in range(10)],
    ]
    first = eligible_chunks(chunks, limit=5, seed=1)
    assert len(first) == 5 and first == eligible_chunks(chunks, limit=5, seed=1)
    assert all(
        not c.path.startswith("tests/") and not c.path.endswith("_test.py")
        for c in first
    )


def test_parse_questions_accepts_fenced_json_and_rejects_junk():
    assert parse_questions('```json\n["Where is X?", "How does Y work?"]\n```') == [
        "Where is X?",
        "How does Y work?",
    ]
    assert parse_questions("Sure! Here are some questions") == []
    assert parse_questions('[1, "ok question here?"]') == ["ok question here?"]
    assert parse_questions(
        '["a?", "b question here?", "c question here?"]', limit=2
    ) == ["b question here?", "c question here?"]  # "a?" < 10 chars


def test_prompt_contains_inference_text_and_rules():
    c = chunk(path="pkg/a.py", symbol_name="load_config")
    prompt = question_prompt(c)
    assert (
        rerank_text(c) in prompt and "JSON array" in prompt and "at most one" in prompt
    )


def test_mentions_symbol_is_case_insensitive_and_ignores_missing_names():
    assert mentions_symbol(
        "Where is Load_Config defined?", chunk(symbol_name="load_config")
    )
    assert not mentions_symbol("Where is config loaded?", chunk(symbol_name=None))


def test_generation_resumes_and_survives_bad_output(tmp_path):
    out = tmp_path / "q.jsonl"
    assert generate_questions(FakeLLM("not json"), "r", [chunk()], out) == 0
    llm = FakeLLM('["Where is the config file read?", "How are defaults merged?"]')
    chunks = [chunk(), chunk()]
    assert generate_questions(llm, "r", chunks, out) == 4
    assert generate_questions(llm, "r", chunks, out) == 0 and llm.calls == 2
```

A chunk whose answer failed to parse is not marked done, so a re-run retries it once more. The resume test covers chunks that succeeded.

- [ ] **Step 2: Run them and see them fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py -k "eligible or parse or prompt or mentions or generation" -v`
Expected: FAIL on the missing names.

- [ ] **Step 3: Implement.** The prompt says, in English: you are a developer new to this repository; write exactly 2 questions this chunk answers, one "where / which file" question and one "how / why" question; at most one may contain the exact name `{symbol}`; no line numbers; no questions about the test suite; reply with only a JSON array of 2 strings. `parse_questions` keeps strings of 10–300 characters, dedupes them case-insensitively, keeps the first `limit` items, and returns `[]` on any JSON error. `generate_questions` reads done `chunk_id`s from `out` first and writes one line per question with `flush()` after each chunk. The `questions` subcommand runs all repos with `LLM(settings)` and prints rows, the share of questions that name the symbol, and the cost from the `Usage` totals × the settings prices. It stops when the cost reaches $2.

- [ ] **Step 4: Run the tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py -v`
Expected: PASS

- [ ] **Step 5: Generate for real**

Run: `python -m app.reranker_data questions`
Expected: about 6,000–7,200 rows, cost ≤ $2, symbol-name share between 20% and 60%. If the share is above 60%, tighten the prompt and regenerate a sample before the full run.

- [ ] **Step 6: Commit**

```bash
git add app/reranker_data.py tests/test_reranker_data.py
git commit -m "feat(reranker-data): generate questions for sampled code chunks"
```

### Task 4: Hard negatives and the train/val files

**Files:**
- Modify: `app/reranker_data.py` (add the `pairs` subcommand)
- Test: `tests/test_reranker_data.py`

**Interfaces:**
- Consumes: `_semantic`, `_lexical`, `_merge`, `_Hit`, `extract_identifiers` from `app.ask`; `CachedEmbedder` from `app.retrieval_bench` (cache dir `.cache/reranker-data/embeddings`); `rerank_text`.
- Produces:
  - `candidate_pool(session, source_id, question: str, vector: list[float], settings, top_n: int = 40) -> list[CodeChunk]`
  - `same_place(a, b) -> bool`
  - `pick_negatives(pool: Sequence, positive, k: int = 7) -> list`
  - `build_rows(session_factory, settings, embedder, questions: Path, repos: list[TrainingRepo], out_dir: Path, negatives: int = 7) -> dict[str, int]` writes `train.jsonl` and `val.jsonl`
  - Row schema (Task 5 reads it): `{"repo": str, "question": str, "positive": str, "negatives": [str, ...], "positive_rank": int | null}`. All texts come from `rerank_text`. `positive_rank` is the 1-based rank of the positive in the pool, or null if it is not in the first 40.

- [ ] **Step 1: Write the failing tests**

```python
def test_same_place_overlapping_lines_or_identical_text():
    a = chunk(path="p.py", start=10, end=20, text="def f(): ...")
    assert same_place(a, chunk(path="p.py", start=18, end=30))
    assert not same_place(a, chunk(path="p.py", start=21, end=30))
    assert same_place(a, chunk(path="vendor/p.py", start=1, end=5, text="def f(): ..."))


def test_pick_negatives_skips_positive_and_its_twins_keeps_pool_order():
    pos = chunk(path="p.py", start=10, end=20)
    pool = [
        chunk(path="p.py", start=15, end=25),
        pos,
        chunk(path="a.py"),
        chunk(path="b.py"),
        chunk(path="c.py"),
    ]
    assert [c.path for c in pick_negatives(pool, pos, k=2)] == ["a.py", "b.py"]


def test_rows_are_split_by_repo_and_use_inference_text(tmp_path):
    # fake pool: monkeypatch candidate_pool to return chunks of that repo; two repos, one per split
    counts = build_rows(..., repos=[train_repo, val_repo], out_dir=tmp_path)
    train = read_jsonl(tmp_path / "train.jsonl")
    val = read_jsonl(tmp_path / "val.jsonl")
    assert {r["repo"] for r in train} == {"train-repo"} and {
        r["repo"] for r in val
    } == {"val-repo"}
    assert train[0]["positive"] == rerank_text(positive_chunk)
    assert counts == {"train": len(train), "val": len(val)}
```

- [ ] **Step 2: Run them and see them fail**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py -k "same_place or pick or rows" -v`
Expected: FAIL on the missing names.

- [ ] **Step 3: Implement.** `candidate_pool` repeats the `hybrid-or` branch of `app.retrieval_bench.rank_case`: semantic and any-word lexical with `settings.retrieval_top_k`, `_merge(..., [], settings.retrieval_rrf_k)`, the first `top_n` chunks. `pick_negatives` walks the pool in order, skips `same_place` with the positive, and takes the first `k`. Questions with fewer than 3 usable negatives are dropped. The `pairs` subcommand prints row counts per split, the median `positive_rank`, and the share with `positive_rank` null.

- [ ] **Step 4: Run the tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_reranker_data.py -v`
Expected: PASS

- [ ] **Step 5: Build the files for real**

Run: `python -m app.reranker_data pairs`
Expected: `.cache/reranker-data/train.jsonl` with about 5,000+ rows and `val.jsonl` with about 800+ rows. The positive is in the pool for ≥ 80% of rows; if it is lower, the questions are too vague, so look at 20 of them before training.

- [ ] **Step 6: Full test suite and commit**

Run: `.\.venv\Scripts\python.exe -m pytest -q`
Expected: all PASS.

```bash
git add app/reranker_data.py tests/test_reranker_data.py
git commit -m "feat(reranker-data): mine hard negatives from the production candidate pool"
```

### Task 5: Train on the GPU and export ONNX

**Files:**
- Create: `training/requirements-train.txt`
- Create: `training/train_reranker.py`
- Create: `training/README.md` (setup and run commands only)

**Interfaces:**
- Consumes: `train.jsonl` / `val.jsonl` rows from Task 4.
- Produces: `models/minilm-code-v1/` (PyTorch checkpoint), `models/minilm-code-v1-onnx/` with `model.onnx`, `tokenizer.json` (the layout Task 1 loads) and `parity.json` (32 val pairs with their PyTorch scores), plus `models/minilm-code-v1/val_metrics.json` with the base and tuned model's val MRR@10 and NDCG@10.
- CLI: `python training/train_reranker.py --data .cache/reranker-data --out models/minilm-code-v1 [--epochs 1] [--lr 2e-5] [--batch-size 64] [--max-steps N]`

- [ ] **Step 1: Set up the venv**

```powershell
py -3.13 -m venv .venv-train
.\.venv-train\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv-train\Scripts\pip install -r training/requirements-train.txt
.\.venv-train\Scripts\python -c "import torch; print(torch.cuda.is_available())"
```
Expected: `True`. `requirements-train.txt`: `sentence-transformers>=4.1`, `datasets>=3`, `accelerate>=1`, `optimum[onnxruntime]>=1.24`. Pick the CUDA wheel index that matches driver 621.47 if cu128 is not offered.

- [ ] **Step 2: Implement `training/train_reranker.py`** (does not import `app`).
Load `CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", max_length=512)`. Expand each train row into pairs `(question, text, label)`: 1 for the positive, 0 for each negative. Train with `CrossEncoderTrainer` and `BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(7.0))`, `fp16=True`, `warmup_ratio=0.1`, and `--epochs/--lr/--batch-size/--max-steps`. Evaluate with `CrossEncoderRerankingEvaluator` on the val rows (`documents = [positive] + negatives`, `always_rerank_positives=True`) **before and after** training, and write both results to `val_metrics.json`. Save the model, export with `optimum-cli export onnx --model <out> --task text-classification <out>-onnx`, and write `parity.json`.

- [ ] **Step 3: Smoke run**

Run: `.\.venv-train\Scripts\python training/train_reranker.py --data .cache/reranker-data --out models/smoke --max-steps 5`
Expected: finishes in under 2 minutes and writes `val_metrics.json` and `models/smoke-onnx/model.onnx`.

- [ ] **Step 4: Real run and model choice (val only)**

Run with `--epochs 1`, then `--epochs 2` into `models/minilm-code-v2`. Keep the one with the higher val MRR@10. It must beat the base model's val MRR@10 from the same file; if neither does, stop and review the data (Review Focus 1–2) before continuing.

- [ ] **Step 5: Parity through the app loader** (app venv)

```powershell
.\.venv\Scripts\python -c "import json; from pathlib import Path; from app.rerank import load_local_cross_encoder as L; d=Path('models/minilm-code-v1-onnx'); p=json.loads((d/'parity.json').read_text()); s=L(d); print(max(abs(a-b) for r in p for a,b in [(s(r['query'],[r['document']])[0], r['score'])]))"
```
Expected: a number below `1e-3`.

- [ ] **Step 6: Commit** (code only; `models/` is ignored)

```bash
git add training/
git commit -m "feat(training): fine-tune MiniLM-L6 reranker on code question pairs"
```

### Task 6: Measure on Sherlock and write it up

**Files:**
- Create: `docs/evaluation-runs/retrieval-reranker-finetune-<date>.md` (+ the bench `.md` / `.json`)
- Modify: `docs/evaluation-runs/README.md` (one index row)
- Modify: `README.md` retrieval table and `.env.example` **only if** the acceptance table and the E2E gate pass

**Interfaces:**
- Consumes: the chosen `models/minilm-code-vN-onnx` from Task 5; `python -m app.retrieval_bench`; `python -m app.eval run`.

- [ ] **Step 1: Retrieval bench, once, on the chosen model**

Run: `python -m app.retrieval_bench --rerankers models/minilm-code-v1-onnx --out docs/evaluation-runs/retrieval-reranker-finetune-<date>`
Expected: a report with a `hybrid-or+models/minilm-code-v1-onnx` row. Compare it with the Acceptance table.

- [ ] **Step 2: Latency, best of two uncached runs.** Run nothing else on the laptop meanwhile and do not run pytest at the same time. Time `rerank()` over the 40 hybrid-or candidates for all 65 questions in a fresh process twice, and record the median and p95 of the better run.
Expected: p50 ≤ 1.5 s. It is the same architecture as MiniLM-L6, so about 1.15 s.

- [ ] **Step 3: If the acceptance table passes, run end to end twice**

Run: `$env:RETRIEVAL_RERANKER="models/minilm-code-v1-onnx"; python -m app.eval run` (twice)
Expected: both runs pass the release gate. Record the run ids, citation support, Hit@12, p95 latency and $ per answer.

- [ ] **Step 4: Write the report** in the style of `retrieval-rerankers-2026-12-05.md`: data (repos, rows, cost), training (epochs, val MRR before → after), the Sherlock table next to MiniLM-L6 and bge-base, latency, the E2E runs, and the failed criteria if any. Add the index row. Update `README.md` and set `RETRIEVAL_RERANKER` in `.env.example` only on a full pass.

- [ ] **Step 5: Commit**

```bash
git add docs/evaluation-runs/ README.md .env.example
git commit -m "docs: fine-tuned reranker results on Sherlock"
```

## Out of scope (follow-ups if it works)

- Shipping the model inside Docker (a volume mount or a download at start).
- An int8-quantized ONNX for lower latency.
- Choosing the number of candidates sent to the LLM (12 → 5) based on the new ranking.
