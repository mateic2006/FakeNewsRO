"""Data loading + label encoding for the RO-DBN Transformer pipeline.

Three datasets, two tasks (binary, multiclass).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

# Fixed lexical order for multiclass — D1 and D3 share these 5 classes.
# Sorted alphabetically so the integer assignment is deterministic and
# documented (no dependency on which dataset's LabelEncoder fits first).
MULTICLASS_LABELS: List[str] = [
    "fake_news",
    "misinformation",
    "propaganda",
    "real_news",
    "satire",
]
_MULTICLASS_INDEX = {lab: i for i, lab in enumerate(MULTICLASS_LABELS)}


def encode_labels_binary(labels: Iterable[str], positive_label: str) -> np.ndarray:
    """Map `positive_label` → 1, everything else → 0.

    Each input element is coerced via ``str(...)`` before comparison, so
    non-string label values from HuggingFace datasets (e.g. a numeric
    `tag` column) are handled defensively. Returns shape [N], dtype int64.
    If `positive_label` is not present in `labels`, all elements map to 0.
    """
    return np.array(
        [1 if str(lab) == positive_label else 0 for lab in labels],
        dtype=np.int64,
    )


def encode_labels_multiclass(labels: Iterable[str]) -> np.ndarray:
    """Encode using the fixed `MULTICLASS_LABELS` order.

    Each input element is coerced via ``str(...)`` before lookup, so
    non-string label values from HuggingFace datasets are handled
    defensively. Raises ``ValueError`` if any element is not in
    `MULTICLASS_LABELS`. Returns shape [N], dtype int64.
    """
    out = []
    for lab in labels:
        key = str(lab)
        if key not in _MULTICLASS_INDEX:
            raise ValueError(
                f"Unknown label {key!r}. Expected one of {MULTICLASS_LABELS}."
            )
        out.append(_MULTICLASS_INDEX[key])
    return np.array(out, dtype=np.int64)


# 15 numerical context columns shared by D2 and D3 (identical to the list
# in baseline `dataset.py:CONTEXT_COLUMNS`). Copied here, not imported,
# to keep the package self-contained.
CONTEXT_COLUMNS: List[str] = [
    "total_shares",
    "total_facebook_shares",
    "twitter_shares",
    "pinterest_shares",
    "total_reddit_engagements",
    "num_words",
    "facebook_comments",
    "facebook_shares",
    "facebook_likes",
    "num_linking_domains",
    "wow_count",
    "love_count",
    "haha_count",
    "sad_count",
    "angry_count",
]


def extract_context(
    data,                                  # DataFrame OR ndarray [N, len(columns)]
    columns: Optional[List[str]] = None,
    scaler: Optional[StandardScaler] = None,
    fit: bool = False,
) -> Tuple[np.ndarray, StandardScaler]:
    """Pull context features (DataFrame) or scale an existing matrix (ndarray).

    NaN→0, then StandardScaler fit_transform (if fit=True) or transform.
    """
    if isinstance(data, pd.DataFrame):
        if columns is None:
            columns = CONTEXT_COLUMNS
        matrix = data[columns].to_numpy(dtype=np.float64, copy=True)
        matrix = np.nan_to_num(matrix, nan=0.0)
    else:
        # Already a NaN-filled numpy array (e.g. a slice of bundle.context).
        matrix = np.asarray(data, dtype=np.float64)

    if scaler is None:
        scaler = StandardScaler()
    if fit:
        matrix = scaler.fit_transform(matrix)
    else:
        matrix = scaler.transform(matrix)
    return matrix.astype(np.float32), scaler


# ---------------------------------------------------------------------------
# DataBundle + per-dataset loaders
# ---------------------------------------------------------------------------

@dataclass
class DataBundle:
    """All data needed to run 5-fold CV on a (dataset, task) combination.

    `context` stores the **raw** NaN-filled matrix (unscaled). The CV loop
    re-fits a StandardScaler per fold using only training-fold rows, to
    avoid data leakage.

    `class_weights` is None for all datasets; class weights are computed
    per fold from the training split to avoid label-distribution leakage.

    `compute_class_weights` signals that the CV loop should call
    `compute_class_weights_for_fold(train_y, num_classes)` for each fold
    and pass the result to `train_one_fold`. True for D2 (binary) and D3
    (binary + multiclass), both of which have imbalanced label distributions
    — in D3 multiclass the rare `fake_news` class collapses without it.
    """
    texts: List[str]
    labels: np.ndarray              # int64, shape [N]
    context: Optional[np.ndarray]   # float32, shape [N, 15], or None for D1
    num_classes: int                # 2 (binary) or 5 (multiclass)
    class_weights: Optional[np.ndarray]  # float32, shape [num_classes], or None
    label_names: List[str]          # human-readable order, idx → name
    compute_class_weights: bool = False  # if True, recompute per training fold


def _raw_context_matrix(df: pd.DataFrame) -> np.ndarray:
    """NaN→0 only (no scaling). Scaling happens per fold in the CV loop."""
    matrix = df[CONTEXT_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(matrix, nan=0.0)


def _compute_class_weights(labels: np.ndarray, num_classes: int) -> np.ndarray:
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.arange(num_classes)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return weights.astype(np.float32)


def compute_class_weights_for_fold(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute balanced class weights from a training-fold label array.

    Public wrapper around `_compute_class_weights`. Call this inside the CV
    loop on `train_y` only, so validation-fold label distribution does not
    leak into the weights.

    Returns float32 array of shape [num_classes].
    """
    return _compute_class_weights(labels, num_classes)


def _load_d1(task: str) -> DataBundle:
    from datasets import load_dataset
    hf = load_dataset("mihalca/FakeRO_updated")
    rows = hf["train"]  # single split
    texts = [str(t) for t in rows["content"]]
    raw_labels = [str(t) for t in rows["tag"]]

    if task == "binary":
        labels = encode_labels_binary(raw_labels, positive_label="real_news")
        return DataBundle(
            texts=texts, labels=labels, context=None,
            num_classes=2, class_weights=None,
            label_names=["FAKE", "REAL"],
        )
    elif task == "multiclass":
        labels = encode_labels_multiclass(raw_labels)
        return DataBundle(
            texts=texts, labels=labels, context=None,
            num_classes=len(MULTICLASS_LABELS),
            class_weights=None,
            label_names=list(MULTICLASS_LABELS),
        )
    else:
        raise ValueError(f"Unknown task: {task!r}")


def _load_d2(task: str) -> DataBundle:
    if task != "binary":
        raise ValueError(
            "D2 multiclass not supported (skipped per design — see spec section 2.1)."
        )
    from datasets import load_dataset
    hf = load_dataset("upb-nlp/ro_fake_news")

    # Merge all splits into a single 627-row DataFrame.
    frames = [hf[s].to_pandas() for s in ("train", "validation", "test") if s in hf]
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["body", "supernarrative"]).reset_index(drop=True)

    texts = [str(t) for t in df["body"]]
    raw = [str(t) for t in df["supernarrative"]]
    labels = encode_labels_binary(raw, positive_label="Știre reală")
    context = _raw_context_matrix(df)

    return DataBundle(
        texts=texts, labels=labels, context=context,
        num_classes=2, class_weights=None,
        label_names=["FAKE", "REAL"],
        compute_class_weights=True,
    )


def _load_d3(task: str, csv_path: str) -> DataBundle:
    df = pd.read_csv(csv_path)

    required = {"body_clean", "mapped_class", *CONTEXT_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["body_clean", "mapped_class"]).reset_index(drop=True)
    texts = [str(t) for t in df["body_clean"]]
    raw = [str(t) for t in df["mapped_class"]]

    if task == "binary":
        labels = encode_labels_binary(raw, positive_label="real_news")
        num_classes = 2
        label_names = ["FAKE", "REAL"]
    elif task == "multiclass":
        labels = encode_labels_multiclass(raw)
        num_classes = len(MULTICLASS_LABELS)
        label_names = list(MULTICLASS_LABELS)
    else:
        raise ValueError(f"Unknown task: {task!r}")

    context = _raw_context_matrix(df)
    return DataBundle(
        texts=texts, labels=labels, context=context,
        num_classes=num_classes, class_weights=None,
        label_names=label_names,
        compute_class_weights=True,
    )


def load_data(
    dataset: int,
    task: str,
    csv_path: Optional[str] = None,
) -> DataBundle:
    """Top-level loader. Dispatches to per-dataset implementations."""
    if dataset == 1:
        return _load_d1(task)
    if dataset == 2:
        return _load_d2(task)
    if dataset == 3:
        if not csv_path:
            raise ValueError("--csv_path is required for dataset=3")
        return _load_d3(task, csv_path)
    raise ValueError(f"Unknown dataset: {dataset}")


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class HFFakeNewsDataset(Dataset):
    """Tokenises text once at init time; returns dict[str, Tensor] from __getitem__.

    With context (D2/D3): returns shape-15 context vector.
    Without context (D1): returns a 1-element zero tensor (compatible with
    models that expect the key but ignore the value when `context_dim == 0`).
    """

    def __init__(
        self,
        texts: List[str],
        labels: np.ndarray,
        context: Optional[np.ndarray],
        tokenizer,
        max_length: int = 512,
    ):
        if len(texts) != len(labels):
            raise ValueError(f"texts ({len(texts)}) and labels ({len(labels)}) length mismatch")
        if context is not None and len(context) != len(labels):
            raise ValueError(f"context ({len(context)}) and labels ({len(labels)}) length mismatch")

        encoded = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        # Stored as long tensors, ready for the model.
        self.input_ids = encoded["input_ids"]               # [N, max_length]
        self.attention_mask = encoded["attention_mask"]     # [N, max_length]
        self.labels = torch.from_numpy(labels.astype(np.int64))
        if context is not None:
            self.context = torch.from_numpy(context.astype(np.float32))
        else:
            self.context = None
        self._n = len(labels)

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        if self.context is not None:
            ctx = self.context[idx]
        else:
            ctx = torch.zeros(1, dtype=torch.float32)
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "context": ctx,
            "label": self.labels[idx],
        }
