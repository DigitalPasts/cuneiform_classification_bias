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
from collections import Counter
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


def _major(version: str) -> int:
    return int(version.split(".")[0])


def _version_ok(version: str, need: str) -> bool:
    """`need` is "<5" or ">=5" (major-version constraints only)."""
    op, major = (need[:2], need[2:]) if need[:2] in (">=", "<=") else (need[:1], need[1:])
    v, m = _major(version), int(major)
    return {"<": v < m, ">=": v >= m, "<=": v <= m, ">": v > m}[op]


def _version_args(grad_ckpt: bool) -> dict:
    """TrainingArguments that were renamed in transformers 5. v5: `warmup_steps` takes a
    float ratio and gradient checkpointing is "activation checkpointing"; v4 needs
    `warmup_ratio` (a float `warmup_steps` would silently mean ~0 warmup steps)."""
    import transformers
    ckpt_kwargs = {"use_reentrant": False} if grad_ckpt else None
    if _major(transformers.__version__) >= 5:
        return {"warmup_steps": C.WARMUP_RATIO, "activation_checkpointing": grad_ckpt,
                "activation_checkpointing_kwargs": ckpt_kwargs}
    return {"warmup_ratio": C.WARMUP_RATIO, "gradient_checkpointing": grad_ckpt,
            "gradient_checkpointing_kwargs": ckpt_kwargs}


def _acc(gold, pred):
    from sklearn.metrics import accuracy_score
    return accuracy_score(gold, pred)


def _f1(gold, pred, average):
    from sklearn.metrics import f1_score
    return f1_score(gold, pred, average=average, zero_division=0)


def _compute_metrics(eval_pred):
    """Unit (chunk)-level metrics; also what early stopping / LR selection use."""
    logits, labels = eval_pred
    preds = np.asarray(logits).argmax(-1)
    return {"accuracy": _acc(labels, preds), "f1_macro": _f1(labels, preds, "macro"),
            "f1_weighted": _f1(labels, preds, "weighted")}


def train_one(model_key: str, task: str, level: str, lr: float, seed: int, *,
              epochs: int | None = None, out_dir: Path | None = None) -> dict:
    import pandas as pd
    import torch
    import transformers
    from datasets import Dataset
    from transformers import (DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainerCallback, TrainingArguments, set_seed)

    class _FreeCachedMemory(TrainerCallback):
        # Release the CUDA blocks cached from training before each epoch's evaluation:
        # otherwise eval allocates on top of them and, on Windows, spills past 24 GB into
        # system RAM (ByT5: eval 10-30x slower; worklog §9.2). No effect on results.
        def on_epoch_end(self, args, state, control, **kw):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    set_seed(seed)
    spec = C.MODELS[model_key]
    need = spec.get("transformers")
    if need and not _version_ok(transformers.__version__, need):
        raise RuntimeError(
            f"{model_key} must run with transformers {need} (found "
            f"{transformers.__version__}); see MODEL_GRID_GUIDE.md. "
            f"{spec.get('transformers_why', '')}")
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

    emb_snap = None
    if C.SAVE_EMB and n_added:
        # added rows + a fixed sample of pretrained rows, before training
        n_vocab = len(tokenizer)
        new_ids = torch.arange(n_vocab - n_added, n_vocab)
        g = torch.Generator().manual_seed(0)
        base_ids = torch.randperm(n_vocab - n_added, generator=g)[:C.N_BASE_SAMPLE].sort().values
        w = model.get_input_embeddings().weight.detach()
        freq = Counter(i for ids in ds["train"]["input_ids"] for i in ids if i >= n_vocab - n_added)
        emb_snap = {"tokens": tokenizer.convert_ids_to_tokens(new_ids.tolist()),
                    "new_ids": new_ids, "base_ids": base_ids,
                    "new_init": w[new_ids].float().cpu().clone(),
                    "base_init": w[base_ids].float().cpu().clone(),
                    "train_freq": torch.tensor([freq.get(int(i), 0) for i in new_ids])}
    collator = DataCollatorWithPadding(tokenizer)

    use_bf16 = bool(C.BF16 and device == "cuda" and torch.cuda.is_bf16_supported())
    grad_ckpt = bool(spec.get("grad_ckpt", False))
    version_args = _version_args(grad_ckpt)
    tag = C.run_tag(model_key, task, level, lr, seed)
    ckpt_dir = C.OUT_DIR / "_ckpt" / tag
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs or C.EPOCHS,
        learning_rate=lr,
        per_device_train_batch_size=spec["batch"],
        gradient_accumulation_steps=spec.get("grad_accum", 1),
        per_device_eval_batch_size=spec.get("eval_batch", C.EVAL_BATCH),
        weight_decay=C.WEIGHT_DECAY,
        **version_args,                                # warmup + grad checkpointing (v4/v5)
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        save_only_model=True,                          # best-epoch reload only; no optimizer
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        report_to="none",
        seed=seed,
        data_seed=seed,
        bf16=use_bf16, fp16=False,                     # no fp16: unstable for T5-family
        dataloader_pin_memory=(device == "cuda"),
        use_cpu=(device == "cpu"),
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds["train"], eval_dataset=ds["val"],
        processing_class=tokenizer, data_collator=collator,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=C.EARLY_STOP_PATIENCE),
                   _FreeCachedMemory()],
    )

    with EnergyMeter(enabled=C.LOG_ENERGY and device == "cuda") as meter:
        trainer.train()
        if device == "cuda":
            torch.cuda.empty_cache()                   # see _FreeCachedMemory
        test_out = trainer.predict(ds["test"])
        val_out = trainer.predict(ds["val"], metric_key_prefix="val")
    cost = meter.result()
    if emb_snap is not None:   # after the best-epoch reload: the weights that were tested
        w = trainer.model.get_input_embeddings().weight.detach()
        emb_snap["new_final"] = w[emb_snap["new_ids"].to(w.device)].float().cpu()
        emb_snap["base_final"] = w[emb_snap["base_ids"].to(w.device)].float().cpu()
    # per-epoch VAL macro-F1 (what early stopping / best-epoch reload use), for the
    # epoch-budget analysis (worklog §9.5): where each run peaked and whether it was still rising
    val_curve = [round(float(h["eval_f1_macro"]), 4) for h in trainer.state.log_history
                 if "eval_f1_macro" in h]
    best_epoch = (1 + max(range(len(val_curve)), key=lambda i: (val_curve[i], -i))
                  if val_curve else None)

    test_metrics = {k.replace("test_", ""): float(v)
                    for k, v in test_out.metrics.items() if k.startswith("test_")}
    val_metrics = {k: float(v) for k, v in val_out.metrics.items() if k.startswith("val_")}
    preds = np.asarray(test_out.predictions).argmax(-1)
    gold = np.asarray(splits["test"][1])

    # text level: average each parent text's chunk probabilities (worklog §2b)
    text_level = {}
    for part, out in (("test", test_out), ("val", val_out)):
        logits = np.asarray(out.predictions, dtype=float)
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        text_level[part] = D.to_text_level(splits[part][2], probs, splits[part][1])
    text_metrics = {}
    for part, (_, tg, tp, _) in text_level.items():
        text_metrics[f"{part}_text_accuracy"] = float(_acc(tg, tp))
        text_metrics[f"{part}_text_f1_macro"] = float(_f1(tg, tp, "macro"))
        text_metrics[f"{part}_text_f1_weighted"] = float(_f1(tg, tp, "weighted"))
        text_metrics[f"n_{part}_texts"] = len(tg)

    result = {
        "tag": tag, "model": model_key, "hf": spec["hf"], "family": spec["family"],
        "task": task, "level": level, "lr": lr, "seed": seed,
        "device": device, "bf16": use_bf16, "grad_ckpt": grad_ckpt,
        "batch": spec["batch"], "grad_accum": spec.get("grad_accum", 1),
        "eval_batch": spec.get("eval_batch", C.EVAL_BATCH),
        "n_classes": len(classes), "max_len": spec["max_len"],
        "vocab_added": n_added,
        "emb_init": C.EMB_INIT if n_added else None,
        "emb_init_stats": dict(M.LAST_INIT_STATS) if C.EMB_INIT != "mean" else None,
        "n_train": len(splits["train"][0]), "n_test": len(splits["test"][0]),
        "epochs_max": epochs or C.EPOCHS,
        "epochs_run": float(trainer.state.epoch or 0),
        "early_stop_patience": C.EARLY_STOP_PATIENCE,
        "best_epoch": best_epoch,
        "val_curve": val_curve,
        "best_val_f1_macro_during_training": trainer.state.best_metric,
        **{f"test_{k}": v for k, v in test_metrics.items()},
        **val_metrics,
        **text_metrics,
        "dataset": C.DATASET.name,
        **cost,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": splits["test"][2],
                  "parent_id": D.parent_of().loc[splits["test"][2]].values,
                  "gold": [classes[i] for i in gold],
                  "pred": [classes[i] for i in preds]}).to_csv(
        out_dir / f"{tag}_test_preds.csv", index=False, encoding="utf-8")
    tid, tg, tp, tn = text_level["test"]
    pd.DataFrame({"id": tid, "gold": [classes[i] for i in tg],
                  "pred": [classes[i] for i in tp], "n_units": tn}).to_csv(
        out_dir / f"{tag}_test_text_preds.csv", index=False, encoding="utf-8")
    if emb_snap is not None:
        torch.save(emb_snap, out_dir / f"{tag}_emb.pt")
    # JSON last: its existence marks the run as complete (run_grid.py resumes on it).
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not C.KEEP_CHECKPOINTS and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    energy = (f", {cost['gpu_energy_wh']} Wh" if cost.get("gpu_energy_wh") is not None else "")
    print(f"[{tag}] val f1M={result.get('val_f1_macro', float('nan')):.3f} | "
          f"test acc={result.get('test_accuracy'):.3f} f1M={result.get('test_f1_macro'):.3f} "
          f"(texts: acc={result['test_text_accuracy']:.3f} "
          f"f1M={result['test_text_f1_macro']:.3f}) "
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
