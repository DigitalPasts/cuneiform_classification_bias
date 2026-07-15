"""
Fine-tune ONE cell of the grid: (model × word-level × task). Train on TRAIN, select the
best epoch on VAL macro-F1 (early stopping), report on TEST. Writes a metrics JSON +
test predictions to `results/models/`.

Device: auto MPS (Apple Silicon) → CUDA → CPU. On MPS, fp16/bf16 are off and an op
fallback is enabled. **Smoke-test one cheap cell before launching the full grid**, e.g.:

    PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/models/train.py \
        --model camelbert --task period --level normalization --epochs 1

Full-precision defaults; see config.py for hyperparameters.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import config as C
import data as D
import modeling as M

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.asarray(logits).argmax(-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0)}


def train_one(model_key: str, task: str, level: str, *, epochs: int | None = None) -> dict:
    import torch
    from datasets import Dataset
    from transformers import (DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    set_seed(C.SEED)
    spec = C.MODELS[model_key]
    device = C.get_device()
    splits, classes = D.get_task_level(task, level)

    model, tokenizer = M.build(model_key, classes)
    n_added = M.maybe_extend_vocab(model_key, model, tokenizer, splits["train"][0])

    def make_ds(part):
        texts, labels = splits[part]
        return Dataset.from_dict({"text": texts, "labels": labels})

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=spec["max_len"])

    ds = {p: make_ds(p).map(tok, batched=True, remove_columns=["text"])
          for p in ("train", "val", "test")}
    collator = DataCollatorWithPadding(tokenizer)

    tag = f"{model_key}_{task}_{level}"
    ckpt_dir = C.OUT_DIR / "_ckpt" / tag
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs or C.EPOCHS,
        learning_rate=spec["lr"],
        per_device_train_batch_size=spec["batch"],
        per_device_eval_batch_size=C.EVAL_BATCH,
        weight_decay=C.WEIGHT_DECAY,
        warmup_ratio=C.WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=C.SEED,
        fp16=False, bf16=False,                       # MPS-safe
        dataloader_pin_memory=(device == "cuda"),
        use_cpu=(device == "cpu"),
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        tokenizer=tokenizer, data_collator=collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=C.EARLY_STOP_PATIENCE)],
    )
    trainer.train()

    test_out = trainer.predict(ds["test"])
    test_metrics = {k.replace("test_", ""): float(v)
                    for k, v in test_out.metrics.items() if k.startswith("test_")}
    val_metrics = {k.replace("eval_", "val_"): float(v)
                   for k, v in trainer.evaluate(ds["val"]).items()
                   if k.startswith("eval_")}

    result = {
        "model": model_key, "hf": spec["hf"], "family": spec["family"],
        "task": task, "level": level, "device": device,
        "n_classes": len(classes), "max_len": spec["max_len"],
        "vocab_added": n_added,
        "n_train": len(splits["train"][0]), "n_test": len(splits["test"][0]),
        **{f"test_{k}": v for k, v in test_metrics.items()},
        **val_metrics,
    }

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUT_DIR / f"{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(C.OUT_DIR / f"{tag}_preds.npy",
            np.asarray(test_out.predictions).argmax(-1))
    if not C.KEEP_CHECKPOINTS and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    print(f"[{tag}] test acc={result.get('test_accuracy'):.3f} "
          f"f1M={result.get('test_f1_macro'):.3f} (device={device}, +{n_added} vocab)")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--task", required=True, choices=C.TASKS)
    ap.add_argument("--level", required=True, choices=list(C.LEVELS))
    ap.add_argument("--epochs", type=int, default=None, help="override (e.g. 1 for a smoke test)")
    args = ap.parse_args()
    train_one(args.model, args.task, args.level, epochs=args.epochs)


if __name__ == "__main__":
    main()
