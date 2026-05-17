"""Single-fold training loop + evaluation + metric computation.

Used by `grid_search.py` and `ablation.py`. Each call to `train_one_fold`
trains a fresh model from scratch (no warm-starting between folds).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from .data import HFFakeNewsDataset
from .model import TransformerRoDBN


@dataclass
class FoldResult:
    accuracy: float
    precision: float
    recall: float
    f1_macro: float
    train_time_sec: float
    epochs_run: int
    best_epoch: int
    # Populated only when train_one_fold(..., track_best_state=True). Not
    # serialized to CSV — see `to_row` below.
    best_state: Optional[Dict] = field(default=None, repr=False, compare=False)

    def to_row(self) -> Dict:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_macro": self.f1_macro,
            "train_time_sec": self.train_time_sec,
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Macro precision/recall/F1 + accuracy. zero_division=0 for safety."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.no_grad()
def evaluate(model, dataloader, device) -> Dict[str, float]:
    """Run model on all batches and return macro metrics."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        ctx = batch["context"].to(device)
        labels = batch["label"].to(device)
        logits = model(input_ids, attn, ctx)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return compute_metrics(y_true, y_pred)


def _set_seed(seed: int) -> None:
    import random
    import os
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def train_one_fold(
    *,
    model_name: str,
    num_classes: int,
    context_dim: int,
    use_lora: bool,
    train_ds: HFFakeNewsDataset,
    val_ds: HFFakeNewsDataset,
    lr: float,
    weight_decay: float,
    per_device_batch_size: int,       # effective batch size = physical GPU batch
    num_epochs: int,
    patience: int,
    class_weights: Optional[np.ndarray],
    device: torch.device,
    lora_r: int = 8,
    fusion_dropout: float = 0.3,
    pre_fusion_norm: bool = True,
    track_best_state: bool = False,
    seed: int = 42,
) -> FoldResult:
    """Train a single CV fold. Returns metrics on val + wall-clock training time."""
    _set_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=per_device_batch_size, shuffle=True,
        num_workers=2, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=per_device_batch_size, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda"),
    )

    model = TransformerRoDBN(
        model_name=model_name,
        num_classes=num_classes,
        context_dim=context_dim,
        use_lora=use_lora,
        lora_r=lora_r,
        fusion_dropout=fusion_dropout,
        pre_fusion_norm=pre_fusion_norm,
    ).to(device)

    if class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    # Only optimize parameters that require grad (LoRA + classifier when
    # use_lora=True; or just classifier + context branch when use_lora=False).
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    total_steps = max(1, len(train_loader) * num_epochs)
    warmup_steps = max(1, int(0.1 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            step / max(1, warmup_steps)
            if step < warmup_steps
            else max(0.0, (total_steps - step) / max(1, (total_steps - warmup_steps)))
        ),
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    epochs_run = 0
    t0 = time.perf_counter()
    best_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_macro": 0.0}
    best_state: Optional[Dict] = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            ctx = batch["context"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids, attn, ctx)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() == scale_before:
                scheduler.step()

        epochs_run = epoch
        val_metrics = evaluate(model, val_loader, device)
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            epochs_no_improve = 0
            best_metrics = val_metrics
            if track_best_state:
                # Snapshot the *best* epoch's weights, not the last — early
                # stopping leaves the model on a worse epoch otherwise.
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    return FoldResult(
        accuracy=best_metrics["accuracy"],
        precision=best_metrics["precision"],
        recall=best_metrics["recall"],
        f1_macro=best_metrics["f1_macro"],
        train_time_sec=train_time,
        epochs_run=epochs_run,
        best_epoch=best_epoch,
        best_state=best_state,
    )
