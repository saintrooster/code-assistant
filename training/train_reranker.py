"""Fine-tune the MiniLM-L6 cross-encoder on code questions and export it to ONNX.

Runs in the training venv (see training/README.md), not the app venv:

    python training/train_reranker.py --data .cache/reranker-data --out models/minilm-code-v1

Reads train.jsonl and val.jsonl written by ``python -m app.reranker_data pairs``.
Writes the PyTorch model to --out, its ONNX export to <out>-onnx (model.onnx,
tokenizer.json, parity.json) and the validation scores before and after
training to <out>/val_metrics.json. Validation uses the val repositories only;
Sherlock is never read here.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from sentence_transformers.cross_encoder import (
    CrossEncoder,
    CrossEncoderTrainer,
    CrossEncoderTrainingArguments,
)
from sentence_transformers.cross_encoder.evaluation import (
    CrossEncoderRerankingEvaluator,
)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

BASE_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LENGTH = 512  # app/rerank.py LOCAL_MAX_TOKENS
PARITY_PAIRS = 32


def read_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def to_pairs(rows: list[dict]) -> Dataset:
    """One (question, text, label) row per positive and per negative."""
    queries, texts, labels = [], [], []
    for row in rows:
        for text, label in [(row["positive"], 1.0)] + [
            (negative, 0.0) for negative in row["negatives"]
        ]:
            queries.append(row["question"])
            texts.append(text)
            labels.append(label)
    return Dataset.from_dict({"query": queries, "text": texts, "label": labels})


def evaluator(rows: list[dict]) -> CrossEncoderRerankingEvaluator:
    samples = [
        {
            "query": row["question"],
            "positive": [row["positive"]],
            "documents": row["negatives"],
        }
        for row in rows
    ]
    return CrossEncoderRerankingEvaluator(
        samples=samples,
        at_k=10,
        always_rerank_positives=True,
        name="val",
        batch_size=64,
        show_progress_bar=False,
    )


def export_onnx(model_dir: Path, onnx_dir: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "optimum.exporters.onnx",
            "--model",
            str(model_dir),
            "--task",
            "text-classification",
            # The folder also holds sentence-transformers files; without this
            # optimum treats it as an embedding model and refuses the task.
            "--library-name",
            "transformers",
            str(onnx_dir),
        ],
        check=True,
    )
    for required in ("model.onnx", "tokenizer.json"):
        if not (onnx_dir / required).is_file():
            raise SystemExit(f"ONNX export has no {required} in {onnx_dir}")


def write_parity(model: CrossEncoder, rows: list[dict], onnx_dir: Path) -> None:
    """Raw logits for a few val pairs, to check the app's ONNX loader against."""
    pairs = []
    for row in rows:
        pairs.append((row["question"], row["positive"]))
        pairs.append((row["question"], row["negatives"][0]))
        if len(pairs) >= PARITY_PAIRS:
            break
    scores = model.predict(pairs, activation_fn=torch.nn.Identity())
    records = [
        {"query": query, "document": document, "score": float(score)}
        for (query, document), score in zip(pairs, scores, strict=True)
    ]
    (onnx_dir / "parity.json").write_text(json.dumps(records), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".cache/reranker-data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--report-to", default="none", help="none or tensorboard")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("warning: CUDA is not available, training on the CPU")
    train_rows = read_rows(args.data / "train.jsonl")
    val_rows = read_rows(args.data / "val.jsonl")
    negatives = max(len(row["negatives"]) for row in train_rows)
    print(f"train rows {len(train_rows)}, val rows {len(val_rows)}")

    model = CrossEncoder(BASE_MODEL, max_length=MAX_LENGTH)
    check = evaluator(val_rows)
    before = check(model)
    print(f"val before: {before}")

    training_args = CrossEncoderTrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="no",
        eval_strategy="no",
        report_to=args.report_to,
        seed=0,
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=training_args,
        train_dataset=to_pairs(train_rows),
        loss=BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(float(negatives))),
    )
    started = time.monotonic()
    trainer.train()
    minutes = (time.monotonic() - started) / 60

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    # After fp16 training the in-memory model still predicts in half precision.
    # Score the saved model in fp32, which is what the ONNX export runs in.
    model = CrossEncoder(
        str(args.out), max_length=MAX_LENGTH, model_kwargs={"dtype": torch.float32}
    )
    after = check(model)
    print(f"val after: {after}")
    metrics = {
        "base_model": BASE_MODEL,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "train_minutes": round(minutes, 2),
        "before": before,
        "after": after,
    }
    (args.out / "val_metrics.json").write_text(
        json.dumps(metrics, indent=1), encoding="utf-8"
    )

    onnx_dir = args.out.with_name(args.out.name + "-onnx")
    export_onnx(args.out, onnx_dir)
    write_parity(model, val_rows, onnx_dir)
    print(f"saved {args.out} and {onnx_dir} ({minutes:.1f} min of training)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
