"""Out-of-fold confusion matrix for the RO-DBN Transformer.

Runs 5-fold stratified CV with per-fold class weights and a single fixed
hyperparameter combo (the best from Grid Search). Collects val predictions
from each fold into one OOF prediction array covering every sample, then
renders a confusion matrix using a red→yellow→green palette normalized by
row (recall view).

Diagnostic pipeline — does not touch `ablation.csv` or `grid_search.csv`.
Intended for the case where ablation already ran without class weights and
the rare class (e.g. `fake_news` on DS3 multiclass) collapsed to 0 predictions.

    python -m rodbn_transformer.oof_cm --csv_path mapped_dataset.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer

from .checkpoint import CHECKPOINT_FILENAME, BestModelTracker
from .cv import stratified_kfold_indices
from .data import (
    HFFakeNewsDataset,
    compute_class_weights_for_fold,
    extract_context,
    load_data,
)
from .model import TransformerRoDBN
from .trainer import train_one_fold


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Defaults match the user's confirmed best hyperparameters for DS3 multiclass.
DEFAULT_LR = 5e-5
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_LORA_R = 16
DEFAULT_FUSION_DROPOUT = 0.1
DEFAULT_PRE_FUSION_NORM = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OOF confusion matrix with per-fold class weights")
    p.add_argument("--dataset", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--task", default="multiclass", choices=["binary", "multiclass"])
    p.add_argument("--csv_path", default="mapped_dataset.csv")
    p.add_argument("--output_dir", default="results")
    p.add_argument("--model_name", default="readerbench/RoBERT-large",
                   help="HF model. Default RoBERT-large (matches the best DS3 multiclass run).")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--per_device_batch_size", type=int, default=24,
                   help="Tuned for RoBERT-large on ~16 GB VRAM (Colab T4) at max_length=512.")
    p.add_argument("--num_epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--lora_r", type=int, default=DEFAULT_LORA_R)
    p.add_argument("--fusion_dropout", type=float, default=DEFAULT_FUSION_DROPOUT)
    p.add_argument("--no_save_best", action="store_true",
                   help="Skip BestModelTracker — do not overwrite best_model.pt.")
    return p.parse_args()


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    logger.warning("CUDA not available — falling back to CPU. Training will be VERY slow.")
    return torch.device("cpu")


@torch.no_grad()
def predict_fold(model, dataloader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (preds [N], probs [N, K]) for one validation fold."""
    model.eval()
    preds: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        ctx = batch["context"].to(device)
        logits = model(input_ids, attn, ctx)
        p = torch.softmax(logits.float(), dim=1)
        preds.append(p.argmax(dim=1).cpu().numpy())
        probs.append(p.cpu().numpy())
    return np.concatenate(preds), np.concatenate(probs, axis=0)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str],
    *,
    title: str,
    figsize=(6, 5),
):
    """V4 — paletă verde→roșu, normalizat pe rânduri (recall), valori 0-1 fără %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import seaborn as sns

    custom_cmap = mcolors.LinearSegmentedColormap.from_list(
        "red_to_green", ["#d62728", "#f7e463", "#2ca02c"]
    )
    num_classes = len(label_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    sns.set_theme(style="white", font_scale=1.0)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap=custom_cmap, cbar=True,
        xticklabels=label_names, yticklabels=label_names,
        square=True, linewidths=0.5, linecolor="white",
        vmin=0, vmax=1, ax=ax,
    )
    ax.set_xlabel("Predicție", fontweight="bold")
    ax.set_ylabel("Etichetă reală", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    return fig, cm


def main() -> None:
    args = parse_args()
    device = _device()

    bundle = load_data(dataset=args.dataset, task=args.task, csv_path=args.csv_path)
    logger.info(
        "Loaded %d samples, num_classes=%d, has_context=%s, compute_class_weights=%s",
        len(bundle.texts), bundle.num_classes,
        bundle.context is not None, bundle.compute_class_weights,
    )

    output_dir = Path(args.output_dir) / f"ds{args.dataset}_{args.task}"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    folds = list(stratified_kfold_indices(bundle.labels, n_splits=args.n_splits, seed=args.seed))

    save_best = not args.no_save_best
    best_tracker = (
        BestModelTracker(output_dir / CHECKPOINT_FILENAME) if save_best else None
    )
    if best_tracker is not None:
        logger.info("BestModelTracker active — previous best F1=%.4f at %s",
                    best_tracker.best_f1, best_tracker.path)

    n_samples = len(bundle.labels)
    oof_pred = np.full(n_samples, fill_value=-1, dtype=np.int64)
    oof_prob = np.full((n_samples, bundle.num_classes), fill_value=np.nan, dtype=np.float32)
    oof_true = bundle.labels.copy()

    fold_metrics: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_texts = [bundle.texts[i] for i in train_idx]
        val_texts = [bundle.texts[i] for i in val_idx]
        train_y = bundle.labels[train_idx]
        val_y = bundle.labels[val_idx]

        if bundle.context is not None:
            train_ctx_raw = bundle.context[train_idx]
            val_ctx_raw = bundle.context[val_idx]
            train_ctx, scaler = extract_context(train_ctx_raw, fit=True)
            val_ctx, _ = extract_context(val_ctx_raw, scaler=scaler, fit=False)
            context_dim = train_ctx.shape[1]
        else:
            train_ctx = None
            val_ctx = None
            context_dim = 0
            scaler = None

        train_ds = HFFakeNewsDataset(train_texts, train_y, train_ctx, tokenizer, args.max_length)
        val_ds = HFFakeNewsDataset(val_texts, val_y, val_ctx, tokenizer, args.max_length)

        fold_class_weights = compute_class_weights_for_fold(
            train_y, num_classes=bundle.num_classes
        )
        logger.info(
            "[fold %d/%d] class_weights=%s",
            fold_idx + 1, len(folds),
            np.array2string(fold_class_weights, precision=3),
        )
        logger.info(
            "[fold %d/%d] training full variant (lr=%g, wd=%g, lora_r=%d, fdrop=%.2f)",
            fold_idx + 1, len(folds), args.lr, args.weight_decay, args.lora_r, args.fusion_dropout,
        )

        result = train_one_fold(
            model_name=args.model_name,
            num_classes=bundle.num_classes,
            context_dim=context_dim,
            use_lora=True,
            train_ds=train_ds,
            val_ds=val_ds,
            lr=args.lr,
            weight_decay=args.weight_decay,
            per_device_batch_size=args.per_device_batch_size,
            num_epochs=args.num_epochs,
            patience=args.patience,
            class_weights=fold_class_weights,
            device=device,
            lora_r=args.lora_r,
            fusion_dropout=args.fusion_dropout,
            pre_fusion_norm=DEFAULT_PRE_FUSION_NORM,
            track_best_state=True,
            seed=args.seed,
        )

        logger.info(
            "[fold %d/%d] best epoch=%d  val F1=%.4f acc=%.4f  time=%.1fs",
            fold_idx + 1, len(folds), result.best_epoch,
            result.f1_macro, result.accuracy, result.train_time_sec,
        )
        fold_metrics.append({
            "fold": fold_idx,
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "accuracy": result.accuracy,
            "precision": result.precision,
            "recall": result.recall,
            "f1_macro": result.f1_macro,
            "train_time_sec": result.train_time_sec,
        })

        # Rebuild a fresh model with the same architecture, load the best-epoch
        # weights, and run inference on the held-out fold. The model must be
        # rebuilt (rather than reused from the trainer) because train_one_fold
        # finishes on the LAST epoch's weights, not the best one.
        eval_model = TransformerRoDBN(
            model_name=args.model_name,
            num_classes=bundle.num_classes,
            context_dim=context_dim,
            use_lora=True,
            lora_r=args.lora_r,
            fusion_dropout=args.fusion_dropout,
            pre_fusion_norm=DEFAULT_PRE_FUSION_NORM,
        ).to(device)
        assert result.best_state is not None, "track_best_state=True but no state returned"
        eval_model.load_state_dict(result.best_state)

        val_loader = torch.utils.data.DataLoader(
            val_ds, batch_size=args.per_device_batch_size, shuffle=False,
            num_workers=0, pin_memory=(device.type == "cuda"),
        )
        preds, probs = predict_fold(eval_model, val_loader, device)
        oof_pred[val_idx] = preds
        oof_prob[val_idx] = probs

        if best_tracker is not None:
            saved = best_tracker.maybe_save(
                val_metrics={
                    "accuracy": result.accuracy,
                    "precision": result.precision,
                    "recall": result.recall,
                    "f1_macro": result.f1_macro,
                },
                state_dict=result.best_state,
                model_name=args.model_name,
                num_classes=bundle.num_classes,
                context_dim=context_dim,
                max_length=args.max_length,
                task=args.task,
                dataset_id=args.dataset,
                fold_idx=fold_idx,
                label_names=bundle.label_names,
                hyperparams={
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "lora_r": args.lora_r,
                    "fusion_dropout": args.fusion_dropout,
                    "pre_fusion_norm": DEFAULT_PRE_FUSION_NORM,
                },
                scaler=scaler,
            )
            if saved:
                logger.info("  → saved new best model (F1=%.4f) to %s",
                            result.f1_macro, best_tracker.path)

        del eval_model, result, val_loader, train_ds, val_ds
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if (oof_pred < 0).any():
        missing = int((oof_pred < 0).sum())
        raise RuntimeError(
            f"{missing} samples have no OOF prediction — folds did not cover the dataset."
        )

    report_txt = classification_report(
        oof_true, oof_pred, target_names=bundle.label_names, digits=4, zero_division=0,
    )
    (output_dir / "classification_report_oof.txt").write_text(report_txt, encoding="utf-8")
    logger.info("\n%s", report_txt)

    fold_csv = output_dir / "oof_fold_metrics.csv"
    with fold_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(fold_metrics)
    logger.info("Wrote per-fold metrics → %s", fold_csv)

    pred_csv = output_dir / "oof_predictions.csv"
    prob_cols = [f"prob_{name}" for name in bundle.label_names]
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "y_true", "y_pred", *prob_cols])
        for i in range(n_samples):
            writer.writerow([
                i,
                int(oof_true[i]),
                int(oof_pred[i]),
                *[f"{float(p):.6f}" for p in oof_prob[i]],
            ])
    logger.info("Wrote OOF predictions → %s", pred_csv)

    fig, cm = plot_confusion_matrix(
        oof_true, oof_pred, bundle.label_names,
        title=f"DS{args.dataset} {args.task} — OOF confusion matrix (recall)",
    )
    cm_png = output_dir / "confusion_matrix_oof.png"
    fig.savefig(cm_png, dpi=200, bbox_inches="tight")
    logger.info("Wrote confusion matrix → %s", cm_png)

    cm_csv = output_dir / "confusion_matrix_oof.csv"
    with cm_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *bundle.label_names])
        for i, name in enumerate(bundle.label_names):
            writer.writerow([name, *[int(x) for x in cm[i]]])
    logger.info("Wrote raw confusion matrix counts → %s", cm_csv)


if __name__ == "__main__":
    main()
