"""Grid Search × 5-fold Cross-Validation runner."""
from __future__ import annotations

import itertools
import logging
from pathlib import Path
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer

from .data import DataBundle, HFFakeNewsDataset, extract_context, compute_class_weights_for_fold
from .cv import stratified_kfold_indices
from .trainer import train_one_fold
from .reporter import (
    CSVAppender,
    GS_COLUMNS,
    fold_already_done,
    summarize_grid_search,
    write_best_config,
)


logger = logging.getLogger(__name__)


def _get_param_grid() -> List[Dict]:
    """4 axes × 2 values each = 16 combos.

    Batch size is no longer swept; it is fixed per-run via
    `--per_device_batch_size` (model-aware default in `train.py`).
    """
    return [
        {"lr": lr, "weight_decay": wd, "lora_r": r, "fusion_dropout": d}
        for lr, wd, r, d in itertools.product(
            [2e-5, 5e-5],
            [0.0, 0.01],
            [8, 16],
            [0.1, 0.3],
        )
    ]


def run_grid_search(
    *,
    bundle: DataBundle,
    dataset_label: str,            # e.g. "ds3"
    task: str,                     # "binary" or "multiclass"
    output_dir: Path,
    model_name: str,
    max_length: int,
    per_device_batch_size: int,
    num_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    resume: bool = True,
) -> Dict:
    """Run all 8 hyperparameter combos × 5 folds. Returns the best_config dict."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "grid_search.csv"
    summary_path = output_dir / "grid_search_summary.csv"
    best_path = output_dir / "best_config.json"

    appender = CSVAppender(csv_path, GS_COLUMNS)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    param_grid = _get_param_grid()

    folds = list(stratified_kfold_indices(bundle.labels, n_splits=5, seed=seed))

    try:
        for combo_id, combo in enumerate(param_grid):
            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                if resume and fold_already_done(csv_path, combo_id=combo_id, fold=fold_idx):
                    logger.info(
                        "[%s/%s] combo %d/%d fold %d/%d — already done, skipping",
                        dataset_label, task, combo_id + 1, len(param_grid),
                        fold_idx + 1, len(folds),
                    )
                    continue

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

                train_ds = HFFakeNewsDataset(train_texts, train_y, train_ctx, tokenizer, max_length)
                val_ds = HFFakeNewsDataset(val_texts, val_y, val_ctx, tokenizer, max_length)

                logger.info(
                    "[%s/%s] combo %d/%d (lr=%g,wd=%g,lora_r=%d,fdrop=%.2f) fold %d/%d",
                    dataset_label, task, combo_id + 1, len(param_grid),
                    combo["lr"], combo["weight_decay"],
                    combo["lora_r"], combo["fusion_dropout"],
                    fold_idx + 1, len(folds),
                )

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
                    use_lora=True,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    lr=combo["lr"],
                    weight_decay=combo["weight_decay"],
                    per_device_batch_size=per_device_batch_size,
                    num_epochs=num_epochs,
                    patience=patience,
                    class_weights=fold_class_weights,
                    device=device,
                    lora_r=combo["lora_r"],
                    fusion_dropout=combo["fusion_dropout"],
                    seed=seed,
                )

                row = {
                    "combo_id": combo_id,
                    "lr": combo["lr"],
                    "weight_decay": combo["weight_decay"],
                    "lora_r": combo["lora_r"],
                    "fusion_dropout": combo["fusion_dropout"],
                    "fold": fold_idx,
                    **result.to_row(),
                }
                appender.append(row)
                logger.info(
                    "  → val F1=%.4f acc=%.4f time=%.1fs",
                    result.f1_macro, result.accuracy, result.train_time_sec,
                )
    finally:
        appender.close()

    summary = summarize_grid_search(csv_path, summary_path)
    return write_best_config(summary, best_path, dataset_label, task)
