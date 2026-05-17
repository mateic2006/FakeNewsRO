"""Best-model checkpointing for the RO-DBN Transformer pipeline.

Tracks the highest val F1-macro seen across CV folds (per dataset/task) and
saves a single self-contained `best_model.pt` for inference in a web app —
weights, architecture hyperparams, tokenizer name, label names, and the
fitted StandardScaler for context features.

Only enabled for the datasets in `SAVE_MODEL_FOR_DATASETS` (D1 and D3) since
D2 is not a target for the web app.

Resume-safe: on init the tracker re-reads its own file and keeps the
previous best F1 as the threshold, so partial reruns do not overwrite a
better model with a worse one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler


SAVE_MODEL_FOR_DATASETS = {1, 3}
CHECKPOINT_FILENAME = "best_model.pt"


class BestModelTracker:
    """Persists the (single) highest-F1 fold model for one (dataset, task)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.best_f1 = -1.0
        if self.path.exists():
            try:
                prev = torch.load(self.path, map_location="cpu", weights_only=False)
                self.best_f1 = float(prev.get("val_metrics", {}).get("f1_macro", -1.0))
            except Exception:
                self.best_f1 = -1.0

    def maybe_save(
        self,
        *,
        val_metrics: Dict[str, float],
        state_dict: Dict,
        model_name: str,
        num_classes: int,
        context_dim: int,
        max_length: int,
        task: str,
        dataset_id: int,
        fold_idx: int,
        label_names: List[str],
        hyperparams: Dict,
        scaler: Optional[StandardScaler],
    ) -> bool:
        """Write the checkpoint iff `val_metrics["f1_macro"]` beats the
        previous best. Returns True on save, False otherwise.
        """
        val_f1 = float(val_metrics["f1_macro"])
        if val_f1 <= self.best_f1:
            return False
        self.best_f1 = val_f1

        payload = {
            "state_dict": state_dict,
            "model_name": model_name,
            "num_classes": num_classes,
            "context_dim": context_dim,
            "max_length": max_length,
            "task": task,
            "dataset_id": dataset_id,
            "fold_idx": fold_idx,
            "val_metrics": dict(val_metrics),
            "label_names": list(label_names),
            "hyperparams": dict(hyperparams),
            "context_scaler_mean": (
                None if scaler is None else np.asarray(scaler.mean_, dtype=np.float32)
            ),
            "context_scaler_scale": (
                None if scaler is None else np.asarray(scaler.scale_, dtype=np.float32)
            ),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, self.path)
        return True


def load_inference_model(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> Tuple["torch.nn.Module", "object", Optional[StandardScaler], Dict]:
    """Reconstruct a deployable model from a saved checkpoint.

    Returns ``(model, tokenizer, scaler, metadata)``. ``scaler`` is ``None``
    for D1 (no context features). The model is in eval mode on ``device``.
    """
    from transformers import AutoTokenizer

    from .model import TransformerRoDBN

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    hparams = ckpt["hyperparams"]
    model = TransformerRoDBN(
        model_name=ckpt["model_name"],
        num_classes=ckpt["num_classes"],
        context_dim=ckpt["context_dim"],
        fusion_dropout=hparams["fusion_dropout"],
        use_lora=True,
        lora_r=hparams["lora_r"],
        pre_fusion_norm=hparams.get("pre_fusion_norm", True),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(ckpt["model_name"], use_fast=True)

    scaler: Optional[StandardScaler] = None
    if ckpt["context_dim"] > 0 and ckpt.get("context_scaler_mean") is not None:
        scaler = StandardScaler()
        scaler.mean_ = np.asarray(ckpt["context_scaler_mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(ckpt["context_scaler_scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)

    metadata = {
        k: ckpt[k]
        for k in (
            "model_name",
            "num_classes",
            "context_dim",
            "max_length",
            "task",
            "dataset_id",
            "fold_idx",
            "val_metrics",
            "label_names",
            "hyperparams",
        )
    }
    return model, tokenizer, scaler, metadata
