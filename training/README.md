# Fine-tuning the code reranker

The steps that build a code-tuned MiniLM-L6 cross-encoder. Sherlock and the golden set are the test set and are never used here. The plan and its reasoning are in [docs/superpowers/plans/2026-12-06-reranker-finetune.md](../docs/superpowers/plans/2026-12-06-reranker-finetune.md).

## 1. Data (app venv, eval database, API keys as for the benchmark)

```powershell
python -m app.reranker_data fetch      # clone training/repos.yaml into eval/train-repos/
python -m app.reranker_data index      # index them; a second run reuses the index
python -m app.reranker_data questions  # LLM questions, .cache/reranker-data/questions/
python -m app.reranker_data pairs      # hard negatives, .cache/reranker-data/{train,val}.jsonl
```

## 2. Training (separate venv, GPU)

```powershell
py -3.13 -m venv .venv-train
.\.venv-train\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv-train\Scripts\pip install -r training/requirements-train.txt
.\.venv-train\Scripts\python training/train_reranker.py --out models/minilm-code-v1
```

This writes `models/minilm-code-v1/` (PyTorch, `val_metrics.json`) and `models/minilm-code-v1-onnx/` (`model.onnx`, `tokenizer.json`, `parity.json`). Add `--report-to tensorboard` (after `pip install tensorboard`) to follow the loss in a browser.

## 3. Use it

```powershell
python -m app.retrieval_bench --rerankers models/minilm-code-v1-onnx
$env:RETRIEVAL_RERANKER = "models/minilm-code-v1-onnx"
```
