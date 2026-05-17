"""Ablation testing — runs `full`, `no_context`, `no_lora` variants on
each fold using the best hyperparameters from Grid Search.

D1 has only 2 variants because it has no context features (no_context
would be redundant with full).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoTokenizer

from .data import DataBundle, HFFakeNewsDataset, extract_context, compute_class_weights_for_fold
from .cv import stratified_kfold_indices
from .trainer import train_one_fold
from .reporter import (
    CSVAppender,
    ABLATION_COLUMNS,
    variant_already_done,
    summarize_ablation,
)
from .checkpoint import BestModelTracker, SAVE_MODEL_FOR_DATASETS, CHECKPOINT_FILENAME


logger = logging.getLogger(__name__)


# Per-dataset ablation variants. Each variant defines
# (use_lora, use_context, pre_fusion_norm). Defaults if a key is missing:
# pre_fusion_norm=True (matches the grid-search architecture).
# `use_context` is enforced only if the bundle actually has a context array.
#
# `no_fusion_norm` is omitted for D1 because there is no context branch — the
# pre-fusion LayerNorm would only re-normalize BERT's [CLS] (which BERT
# already LayerNorms internally), so the ablation has no fusion to measure.
ABLATION_VARIANTS: Dict[int, List[Dict]] = {
    1: [
        {"name": "full",    "use_lora": True,  "use_context": False, "pre_fusion_norm": True},
        {"name": "no_lora", "use_lora": False, "use_context": False, "pre_fusion_norm": True},
    ],
    2: [
        {"name": "full",            "use_lora": True,  "use_context": True,  "pre_fusion_norm": True},
        {"name": "no_context",      "use_lora": True,  "use_context": False, "pre_fusion_norm": True},
        {"name": "no_lora",         "use_lora": False, "use_context": True,  "pre_fusion_norm": True},
        {"name": "no_fusion_norm",  "use_lora": True,  "use_context": True,  "pre_fusion_norm": False},
    ],
    3: [
        {"name": "full",            "use_lora": True,  "use_context": True,  "pre_fusion_norm": True},
        {"name": "no_context",      "use_lora": True,  "use_context": False, "pre_fusion_norm": True},
        {"name": "no_lora",         "use_lora": False, "use_context": True,  "pre_fusion_norm": True},
        {"name": "no_fusion_norm",  "use_lora": True,  "use_context": True,  "pre_fusion_norm": False},
    ],
}


def run_ablation(
    *,
    bundle: DataBundle,
    dataset_id: int,
    dataset_label: str,
    task: str,
    output_dir: Path,
    model_name: str,
    max_length: int,
    per_device_batch_size: int,
    num_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    resume: bool = True,
) -> None:
    """Run ablation variants on 5 folds using best hyperparameters."""
    output_dir = Path(output_dir)
    best_path = output_dir / "best_config.json"
    if not best_path.exists():
        raise FileNotFoundError(
            f"best_config.json missing in {output_dir} — run Grid Search first."
        )
    best = json.loads(best_path.read_text(encoding="utf-8"))
    lr = float(best["lr"])
    weight_decay = float(best["weight_decay"])
    lora_r = int(best["lora_r"])
    fusion_dropout = float(best["fusion_dropout"])

    csv_path = output_dir / "ablation.csv"
    summary_path = output_dir / "ablation_summary.csv"
    appender = CSVAppender(csv_path, ABLATION_COLUMNS)

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    folds = list(stratified_kfold_indices(bundle.labels, n_splits=5, seed=seed))

    variants = ABLATION_VARIANTS[dataset_id]

    # For deployable datasets (D1, D3): persist the highest-F1 fold of the
    # `full` variant for use in the web app. Resume-safe: the tracker
    # re-reads its own file on init.
    save_best_model = dataset_id in SAVE_MODEL_FOR_DATASETS
    best_tracker = (
        BestModelTracker(output_dir / CHECKPOINT_FILENAME) if save_best_model else None
    )

    try:
        for variant in variants:
            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                name = variant["name"]
                if resume and variant_already_done(csv_path, variant=name, fold=fold_idx):
                    logger.info("[%s/%s] %s fold %d — already done, skipping",
                                dataset_label, task, name, fold_idx)
                    continue

                train_texts = [bundle.texts[i] for i in train_idx]
                val_texts = [bundle.texts[i] for i in val_idx]
                train_y = bundle.labels[train_idx]
                val_y = bundle.labels[val_idx]

                need_context = variant["use_context"] and bundle.context is not None
                scaler = None
                if need_context:
                    train_ctx_raw = bundle.context[train_idx]
                    val_ctx_raw = bundle.context[val_idx]
                    train_ctx, scaler = extract_context(train_ctx_raw, fit=True)
                    val_ctx, _ = extract_context(val_ctx_raw, scaler=scaler, fit=False)
                    context_dim = train_ctx.shape[1]
                else:
                    train_ctx = None
                    val_ctx = None
                    context_dim = 0

                train_ds = HFFakeNewsDataset(train_texts, train_y, train_ctx, tokenizer, max_length)
                val_ds = HFFakeNewsDataset(val_texts, val_y, val_ctx, tokenizer, max_length)

                # Only the `full` variant on D1/D3 produces a web-app candidate.
                want_state = best_tracker is not None and name == "full"

                logger.info("[%s/%s] ablation=%s fold %d/%d (lr=%g,wd=%g,lora_r=%d,fdrop=%.2f)",
                            dataset_label, task, name, fold_idx + 1, len(folds),
                            lr, weight_decay, lora_r, fusion_dropout)

                if bundle.compute_class_weights:
                    fold_class_weights = compute_class_weights_for_fold(
                        train_y, num_classes=bundle.num_classes
                    )
                else:
                    fold_class_weights = bundle.class_weights

                result = train_one_fold(
                    model_name=model_name,
                    num_classes=bundle.num_classes,
                    context_dim=context_dim,
                    use_lora=variant["use_lora"],
                    train_ds=train_ds,
                    val_ds=val_ds,
                    lr=lr,
                    weight_decay=weight_decay,
                    per_device_batch_size=per_device_batch_size,
                    num_epochs=num_epochs,
                    patience=patience,
                    class_weights=fold_class_weights,
                    device=device,
                    lora_r=lora_r,
                    fusion_dropout=fusion_dropout,
                    pre_fusion_norm=variant.get("pre_fusion_norm", True),
                    track_best_state=want_state,
                    seed=seed,
                )

                if want_state and result.best_state is not None:
                    saved = best_tracker.maybe_save(
                        val_metrics={
                            "accuracy": result.accuracy,
                            "precision": result.precision,
                            "recall": result.recall,
                            "f1_macro": result.f1_macro,
                        },
                        state_dict=result.best_state,
                        model_name=model_name,
                        num_classes=bundle.num_classes,
                        context_dim=context_dim,
                        max_length=max_length,
                        task=task,
                        dataset_id=dataset_id,
                        fold_idx=fold_idx,
                        label_names=bundle.label_names,
                        hyperparams={
                            "lr": lr,
                            "weight_decay": weight_decay,
                            "lora_r": lora_r,
                            "fusion_dropout": fusion_dropout,
                            "pre_fusion_norm": True,
                        },
                        scaler=scaler,
                    )
                    if saved:
                        logger.info("  → saved new best model (F1=%.4f) to %s",
                                    result.f1_macro, best_tracker.path)
                # Drop the snapshot regardless to keep memory bounded between folds.
                result.best_state = None

                row = {
                    "variant": name,
                    "fold": fold_idx,
                    "accuracy": result.accuracy,
                    "precision": result.precision,
                    "recall": result.recall,
                    "f1_macro": result.f1_macro,
                    "train_time_sec": result.train_time_sec,
                    "epochs_run": result.epochs_run,
                }
                appender.append(row)
                logger.info("  → val F1=%.4f acc=%.4f time=%.1fs",
                            result.f1_macro, result.accuracy, result.train_time_sec)
    finally:
        appender.close()

    summarize_ablation(csv_path, summary_path)
