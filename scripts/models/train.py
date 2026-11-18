"""
Fine-tune ONE run of the grid: (model × word-level × task) at one learning rate and one
seed. Train on TRAIN, select the best epoch on VAL macro-F1 (early stopping), report on
TEST. Writes to `results/models/runs/<tag>.json` (metrics, LR, seed, wall-clock, GPU
energy) and `<tag>_test_preds.csv` (id, gold, prediction per test text — used by
score_length_bands.py). The LR sweep / seed loop / selection live in run_grid.py.

Device: CUDA → MPS → CPU. bf16 on CUDA when supported (config.BF16). **Smoke-test one
cheap run before launching the grid**, e.g.:

    python scripts/models/train.py --model camelbert --task period --level normalization --epochs 1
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
from energy import EnergyMeter

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score
    logits, labels = eval_pred
    preds = np.asarray(logits).argmax(-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0)}


def train_one(model_key: str, task: str, level: str, lr: float, seed: int, *,
              epochs: int | None = None, out_dir: Path | None = None) -> dict:
    import pandas as pd
    import torch
    import transformers
    from datasets import Dataset
    from transformers import (DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    set_seed(seed)
    spec = C.MODELS[model_key]
    device = C.get_device()
    out_dir = out_dir or C.RUNS_DIR
    splits, classes = D.get_task_level(task, level)

    model, tokenizer = M.build(model_key, classes)
    n_added = M.maybe_extend_vocab(model_key, model, tokenizer, splits["train"][0])

    def make_ds(part):
        texts, labels, _ = splits[part]
        return Dataset.from_dict({"text": texts, "labels": labels})

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=spec["max_len"])

    ds = {p: make_ds(p).map(tok, batched=True, remove_columns=["text"])
          for p in ("train", "val", "test")}
    collator = DataCollatorWithPadding(tokenizer)

    use_bf16 = bool(C.BF16 and device == "cuda" and torch.cuda.is_bf16_supported())
    grad_ckpt = bool(spec.get("grad_ckpt", False))
    tag = C.run_tag(model_key, task, level, lr, seed)
    ckpt_dir = C.OUT_DIR / "_ckpt" / tag
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs or C.EPOCHS,
        learning_rate=lr,
        per_device_train_batch_size=spec["batch"],
        gradient_accumulation_steps=spec.get("grad_accum", 1),
        per_device_eval_batch_size=C.EVAL_BATCH,
        weight_decay=C.WEIGHT_DECAY,
        warmup_ratio=C.WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,                          # best-epoch reload only; no optimizer
        save_safetensors=(spec["family"] != "byte"),   # ByT5 wrapper has shared tensors
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=seed,
        data_seed=seed,
        bf16=use_bf16, fp16=False,                     # no fp16: unstable for T5-family
        gradient_checkpointing=grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
        dataloader_pin_memory=(device == "cuda"),
        use_cpu=(device == "cpu"),
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        processing_class=tokenizer, data_collator=collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=C.EARLY_STOP_PATIENCE)],
    )

    with EnergyMeter(enabled=C.LOG_ENERGY and device == "cuda") as meter:
        trainer.train()
        test_out = trainer.predict(ds["test"])
        val_metrics = {k.replace("eval_", "val_"): float(v)
                       for k, v in trainer.evaluate(ds["val"]).items()
                       if k.startswith("eval_")}
    cost = meter.result()

    test_metrics = {k.replace("test_", ""): float(v)
                    for k, v in test_out.metrics.items() if k.startswith("test_")}
    preds = np.asarray(test_out.predictions).argmax(-1)
    gold = np.asarray(splits["test"][1])

    result = {
        "tag": tag, "model": model_key, "hf": spec["hf"], "family": spec["family"],
        "task": task, "level": level, "lr": lr, "seed": seed,
        "device": device, "bf16": use_bf16, "grad_ckpt": grad_ckpt,
        "batch": spec["batch"], "grad_accum": spec.get("grad_accum", 1),
        "n_classes": len(classes), "max_len": spec["max_len"],
        "vocab_added": n_added,
        "n_train": len(splits["train"][0]), "n_test": len(splits["test"][0]),
        "epochs_max": epochs or C.EPOCHS,
        "epochs_run": float(trainer.state.epoch or 0),
        "best_val_f1_macro_during_training": trainer.state.best_metric,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        **val_metrics,
        **cost,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": splits["test"][2],
                  "gold": [classes[i] for i in gold],
                  "pred": [classes[i] for i in preds]}).to_csv(
        out_dir / f"{tag}_test_preds.csv", index=False, encoding="utf-8")
    # JSON last: its existence marks the run as complete (run_grid.py resumes on it).
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not C.KEEP_CHECKPOINTS and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    energy = (f", {cost['gpu_energy_wh']} Wh" if cost.get("gpu_energy_wh") is not None else "")
    print(f"[{tag}] val f1M={result.get('val_f1_macro', float('nan')):.3f} | "
          f"test acc={result.get('test_accuracy'):.3f} f1M={result.get('test_f1_macro'):.3f} "
          f"(device={device}, +{n_added} vocab, {cost['wall_clock_s']:.0f} s{energy})")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--task", required=True, choices=C.TASKS)
    ap.add_argument("--level", required=True, choices=list(C.LEVELS))
    ap.add_argument("--lr", type=float, default=None,
                    help="learning rate (default: the middle value of the model's sweep)")
    ap.add_argument("--seed", type=int, default=C.SEEDS[0])
    ap.add_argument("--epochs", type=int, default=None, help="override (e.g. 1 for a smoke test)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default results/models/runs/; use e.g. results/models/smoke/ for "
                         "smoke tests so they don't count as grid runs")
    args = ap.parse_args()
    lrs = C.MODELS[args.model]["lrs"]
    lr = args.lr if args.lr is not None else lrs[len(lrs) // 2]
    # A run with an --epochs override is not a grid run: keep it out of runs/ so
    # run_grid.py never mistakes it for a finished cell.
    out_dir = args.out_dir or (C.OUT_DIR / "smoke" if args.epochs is not None else None)
    train_one(args.model, args.task, args.level, lr, args.seed,
              epochs=args.epochs, out_dir=out_dir)


if __name__ == "__main__":
    main()
