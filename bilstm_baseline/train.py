"""
train.py — Training & Evaluation Entry Point
=============================================
Bachelor's Thesis: Fake News Detection in Romanian
Architecture: Dual-Branch Neural Network (BiLSTM + MLP Fusion)

Usage (from the repo root)
──────────────────────────
  # Dataset 1 — text-only
  python bilstm_baseline/train.py --dataset 1 --epochs 15 --batch_size 32 --lr 1e-3

  # Dataset 2 — text + context
  python bilstm_baseline/train.py --dataset 2 --epochs 15 --batch_size 32 --lr 1e-3

  # See all options
  python bilstm_baseline/train.py --help

This script orchestrates:
  1. Loading the chosen HuggingFace dataset.
  2. Building a Vocabulary from the training split.
  3. Creating PyTorch Dataset & DataLoader objects.
  4. Instantiating the DualBranchFakeNewsDetector.
  5. Running the training loop (AdamW + CrossEntropyLoss + early stopping).
  6. Evaluating on the test set (Accuracy, F1-Macro, Classification Report,
     Confusion Matrix).
  7. Saving the best model checkpoint.
"""

import argparse
import json
import logging
import os
import time
import copy
from pathlib import Path
from typing import List, Optional, Tuple, Dict

from dotenv import load_dotenv

# Look for .env at repo root (one level above this module), so the script
# can be invoked from anywhere via `python bilstm_baseline/train.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_REPO_ROOT / ".env")

# Default checkpoint dir sits next to this script, not next to CWD.
_DEFAULT_SAVE_DIR = str(Path(__file__).resolve().parent / "checkpoints")
_DEFAULT_RESULTS_DIR = str(Path(__file__).resolve().parent / "results")
_DEFAULT_CSV_PATH = str(_REPO_ROOT / "mapped_dataset.csv")


def _run_tag(args: argparse.Namespace) -> str:
    """
    Unique identifier for a (dataset, task, ablation) combination.
    Ensures `--no_context` runs don't overwrite the full-context run.
    """
    base = f"ds{args.dataset}_{args.task}"
    if args.no_context and args.dataset != 1:
        base += "_no_context"
    if args.class_weights:
        base += "_cw"
    return base

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Local modules
from dataset import (
    Vocabulary,
    tokenize,
    FakeNewsTextDataset,
    FakeNewsContextDataset,
    CONTEXT_COLUMNS,
    MULTICLASS_LABELS,
    encode_labels_binary,
    encode_labels_multiclass,
    extract_context_features,
    extract_context_features_df,
)
from model import DualBranchFakeNewsDetector

# ---------------------------------------------------------------------------
# Logging configuration — logs are printed to VSCode terminal in real time.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ===========================================================================
# 1.  ARGUMENT PARSER
# ===========================================================================
def parse_args() -> argparse.Namespace:
    """
    Define CLI arguments for easy experimentation from the terminal.
    """
    p = argparse.ArgumentParser(
        description="Train a Dual-Branch Fake News Detector (BiLSTM + MLP)"
    )

    # ---- Dataset selection ----
    p.add_argument(
        "--dataset",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="1 = D1 text-only (FakeRO), 2 = D2 text+context (FaRoC), 3 = D3 local CSV (mapped_dataset.csv)",
    )
    p.add_argument(
        "--task",
        type=str,
        choices=["binary", "multiclass"],
        default="binary",
        help="binary (FAKE/REAL) or multiclass (5 classes: fake_news, misinformation, propaganda, real_news, satire). D2 supports binary only.",
    )
    p.add_argument(
        "--csv_path",
        type=str,
        default=_DEFAULT_CSV_PATH,
        help="Path to D3 CSV (only used when --dataset 3). Default: repo-root/mapped_dataset.csv",
    )

    # ---- Vocabulary / text ----
    p.add_argument("--max_length", type=int, default=512, help="Max token sequence length")
    p.add_argument("--min_freq", type=int, default=2, help="Min word frequency for vocab")
    p.add_argument("--max_vocab", type=int, default=60000, help="Max vocabulary size")

    # ---- Model architecture ----
    p.add_argument("--embed_dim", type=int, default=128, help="Embedding dimension (E)")
    p.add_argument("--lstm_hidden", type=int, default=128, help="LSTM hidden dim per direction (H)")
    p.add_argument("--lstm_layers", type=int, default=2, help="Number of LSTM layers")
    p.add_argument("--mlp_hidden", type=int, default=64, help="MLP branch hidden dim (M)")
    p.add_argument("--fusion_hidden", type=int, default=128, help="Classifier head hidden dim (F)")
    p.add_argument("--dropout", type=float, default=0.3, help="Dropout probability")

    # ---- Training ----
    p.add_argument("--epochs", type=int, default=15, help="Maximum training epochs")
    p.add_argument("--batch_size", type=int, default=32, help="Batch size")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW")
    p.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW weight decay")
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience (epochs)")
    p.add_argument("--val_split", type=float, default=0.15, help="Fraction for validation if no predefined split")
    p.add_argument("--no_context", action="store_true", help="Ignoră ramura de context (D2 sau D3, binary sau multiclass — ablation study). No-op pe D1, care e text-only.")
    p.add_argument("--class_weights", action="store_true", help="Folosește class weights balansate (sklearn 'balanced') în CrossEntropyLoss. Calculate doar pe split-ul de training. Suffix `_cw` în run_tag.")

    # ---- Misc ----
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    p.add_argument("--save_dir", type=str, default=_DEFAULT_SAVE_DIR, help="Directory to save model")
    p.add_argument(
        "--results_dir",
        type=str,
        default=_DEFAULT_RESULTS_DIR,
        help="Directory to save best metrics JSON (results/ds<N>_<task>/metrics.json)",
    )
    p.add_argument("--device", type=str, default="auto", help="Device: 'cpu', 'cuda', or 'auto'")

    return p.parse_args()


# ===========================================================================
# 2.  SEED & DEVICE SETUP
# ===========================================================================
def setup_environment(args: argparse.Namespace) -> torch.device:
    """Set random seeds and determine compute device."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    logger.info("Device: %s", device)
    return device


# ===========================================================================
# 3.  DATA LOADING — Dataset 1 (text-only)
# ===========================================================================
def _encode_for_task(tags: List[str], task: str) -> Tuple:
    """Encode raw string labels for either binary or multiclass."""
    if task == "binary":
        return encode_labels_binary(tags, positive_label="real_news"), 2, ["FAKE", "REAL"]
    if task == "multiclass":
        return encode_labels_multiclass(tags), len(MULTICLASS_LABELS), list(MULTICLASS_LABELS)
    raise ValueError(f"Unknown task: {task!r}")


def load_dataset_1(args: argparse.Namespace) -> Tuple:
    """
    Load the text-only Romanian fake news dataset from HuggingFace.
    Dataset: "mihalca/FakeRO_updated"
    Features: content (text), tag (string label).

    Returns
    -------
    (train_dataset, val_dataset, test_dataset, vocab, context_dim, num_classes, label_names)
    context_dim will be 0 (no metadata).
    """
    from datasets import load_dataset

    logger.info("Loading Dataset 1 (task=%s)", args.task)
    hf = load_dataset("mihalca/FakeRO_updated")

    # This dataset typically has a single 'train' split — we split manually.
    val_raw_hf = None
    if "test" in hf:
        train_raw = hf["train"]
        test_raw = hf["test"]
    else:
        # Split the single split: 70% train, 15% val, 15% test
        full = hf["train"]
        split1 = full.train_test_split(test_size=0.30, seed=args.seed)
        train_raw = split1["train"]
        remaining = split1["test"]
        split2 = remaining.train_test_split(test_size=0.50, seed=args.seed)
        val_raw_hf = split2["train"]
        test_raw = split2["test"]

    # ---- Build vocabulary on training texts ----
    logger.info("Tokenising training corpus for vocabulary ...")
    train_texts = [str(t) for t in train_raw["content"]]
    train_tags = [str(t) for t in train_raw["tag"]]
    tokenised_train = [tokenize(t) for t in train_texts]

    vocab = Vocabulary(min_freq=args.min_freq, max_vocab=args.max_vocab)
    vocab.build(tokenised_train)

    # ---- Encode labels for the requested task ----
    train_labels, num_classes, label_names = _encode_for_task(train_tags, args.task)

    # ---- Create Dataset objects ----
    train_ds = FakeNewsTextDataset(
        train_texts, vocab=vocab, max_length=args.max_length, labels=train_labels,
    )

    # Handle val/test splits
    if val_raw_hf is None:
        # We only had train/test; create val from train.
        train_size = int(len(train_ds) * (1 - args.val_split))
        val_size = len(train_ds) - train_size
        train_ds, val_ds = random_split(
            train_ds, [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )
    else:
        val_texts = [str(t) for t in val_raw_hf["content"]]
        val_tags = [str(t) for t in val_raw_hf["tag"]]
        val_labels, _, _ = _encode_for_task(val_tags, args.task)
        val_ds = FakeNewsTextDataset(
            val_texts, vocab=vocab, max_length=args.max_length, labels=val_labels,
        )

    test_texts = [str(t) for t in test_raw["content"]]
    test_tags = [str(t) for t in test_raw["tag"]]
    test_labels, _, _ = _encode_for_task(test_tags, args.task)
    test_ds = FakeNewsTextDataset(
        test_texts, vocab=vocab, max_length=args.max_length, labels=test_labels,
    )

    logger.info("Dataset 1 ready — Train: %d, Val: %d, Test: %d, num_classes=%d",
                len(train_ds), len(val_ds), len(test_ds), num_classes)
    return train_ds, val_ds, test_ds, vocab, 0, num_classes, label_names


# ===========================================================================
# 4.  DATA LOADING — Dataset 2 (text + context)
# ===========================================================================
def load_dataset_2(args: argparse.Namespace) -> Tuple:
    """
    Load the FaRoC dataset with text + numerical context.
    Dataset: "upb-nlp/ro_fake_news"
    Text: body.  Label: supernarrative ("Știre reală" → 1, else → 0).
    Context: 15 numerical social-engagement / metadata columns.

    Returns
    -------
    (train_dataset, val_dataset, test_dataset, vocab, context_dim, num_classes, label_names)
    context_dim will be len(CONTEXT_COLUMNS) = 15 (or 0 with --no_context).
    """
    if args.task != "binary":
        raise ValueError(
            "D2 multiclass not supported (skipped by design — 10 imbalanced classes). "
            "Use --task binary with --dataset 2."
        )
    from datasets import load_dataset

    logger.info("Loading Dataset 2 (task=binary)")
    hf = load_dataset("upb-nlp/ro_fake_news")

    # ---- Split handling ----
    if "train" in hf and "validation" in hf and "test" in hf:
        train_raw = hf["train"]
        val_raw = hf["validation"]
        test_raw = hf["test"]
        logger.info(f"Folosim partițiile originale: Train={len(train_raw)}, Val={len(val_raw)}, Test={len(test_raw)}")
    else:
        raise ValueError("Dataset-ul UPB nu are partițiile așteptate (train, validation, test)!")

    # ---- Build vocabulary on training texts ----
    logger.info("Tokenising training corpus for vocabulary ...")
    train_texts = [str(t) if t else "" for t in train_raw["body"]]
    train_labels = [str(t) for t in train_raw["supernarrative"]]
    tokenised_train = [tokenize(t) for t in train_texts]

    vocab = Vocabulary(min_freq=args.min_freq, max_vocab=args.max_vocab)
    vocab.build(tokenised_train)

    # ---- Extract & scale numerical context features ----
    # IMPORTANT: fit the scaler on the TRAINING set only to prevent data leakage.
    logger.info("Extracting and scaling %d context features ...", len(CONTEXT_COLUMNS))
    train_ctx, scaler = extract_context_features(train_raw, fit=True)
    val_ctx, _ = extract_context_features(val_raw, scaler=scaler, fit=False)
    test_ctx, _ = extract_context_features(test_raw, scaler=scaler, fit=False)

    # ---- Create Dataset objects ----
    train_ds = FakeNewsContextDataset(
        train_texts, labels_raw=train_labels, context_matrix=train_ctx,
        vocab=vocab, max_length=args.max_length,
    )

    val_texts = [str(t) if t else "" for t in val_raw["body"]]
    val_labels = [str(t) for t in val_raw["supernarrative"]]
    val_ds = FakeNewsContextDataset(
        val_texts, labels_raw=val_labels, context_matrix=val_ctx,
        vocab=vocab, max_length=args.max_length,
    )

    test_texts = [str(t) if t else "" for t in test_raw["body"]]
    test_labels = [str(t) for t in test_raw["supernarrative"]]
    test_ds = FakeNewsContextDataset(
        test_texts, labels_raw=test_labels, context_matrix=test_ctx,
        vocab=vocab, max_length=args.max_length,
    )

    context_dim = 0 if args.no_context else len(CONTEXT_COLUMNS)
    logger.info(
        "Dataset 2 ready — Train: %d, Val: %d, Test: %d, context_dim: %d",
        len(train_ds), len(val_ds), len(test_ds), context_dim,
    )
    return train_ds, val_ds, test_ds, vocab, context_dim, 2, ["FAKE", "REAL"]


# ===========================================================================
# 4b. DATA LOADING — Dataset 3 (local CSV, text + context, shared with the
#                                rodbn_transformer pipeline)
# ===========================================================================
def load_dataset_3(args: argparse.Namespace) -> Tuple:
    """
    Load Dataset 3 from a local CSV file (`mapped_dataset.csv`).
    Text: `body_clean`.  Label: `mapped_class` (5-class taxonomy).
    Context: same 15 numerical columns as D2.

    The CSV does not carry split metadata, so we split stratified 70/15/15
    using the same seed as the rest of the pipeline.

    Returns
    -------
    (train_dataset, val_dataset, test_dataset, vocab, context_dim,
     num_classes, label_names)
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    csv_path = args.csv_path
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"--csv_path not found: {csv_path}. "
            "Pass an absolute path with --csv_path or place mapped_dataset.csv at the repo root."
        )

    logger.info("Loading Dataset 3 from %s (task=%s)", csv_path, args.task)
    df = pd.read_csv(csv_path)

    required = {"body_clean", "mapped_class", *CONTEXT_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["body_clean", "mapped_class"]).reset_index(drop=True)
    texts = [str(t) for t in df["body_clean"]]
    raw_labels = [str(t) for t in df["mapped_class"]]
    labels, num_classes, label_names = _encode_for_task(raw_labels, args.task)

    # ---- Stratified 70 / 15 / 15 split ----
    idx_all = np.arange(len(labels))
    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        idx_all, labels, test_size=0.30, random_state=args.seed, stratify=labels,
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_tmp, y_tmp, test_size=0.50, random_state=args.seed, stratify=y_tmp,
    )

    def _subset(idx):
        return (
            [texts[i] for i in idx],
            labels[idx],
            df.iloc[idx].reset_index(drop=True),
        )

    train_texts, train_y, train_df = _subset(idx_train)
    val_texts, val_y, val_df = _subset(idx_val)
    test_texts, test_y, test_df = _subset(idx_test)

    # ---- Vocabulary built only on training texts ----
    logger.info("Tokenising training corpus for vocabulary ...")
    tokenised_train = [tokenize(t) for t in train_texts]
    vocab = Vocabulary(min_freq=args.min_freq, max_vocab=args.max_vocab)
    vocab.build(tokenised_train)

    # ---- Scale context features on training only ----
    logger.info("Extracting and scaling %d context features ...", len(CONTEXT_COLUMNS))
    train_ctx, scaler = extract_context_features_df(train_df, fit=True)
    val_ctx, _ = extract_context_features_df(val_df, scaler=scaler, fit=False)
    test_ctx, _ = extract_context_features_df(test_df, scaler=scaler, fit=False)

    train_ds = FakeNewsContextDataset(
        train_texts, labels=train_y, context_matrix=train_ctx,
        vocab=vocab, max_length=args.max_length,
    )
    val_ds = FakeNewsContextDataset(
        val_texts, labels=val_y, context_matrix=val_ctx,
        vocab=vocab, max_length=args.max_length,
    )
    test_ds = FakeNewsContextDataset(
        test_texts, labels=test_y, context_matrix=test_ctx,
        vocab=vocab, max_length=args.max_length,
    )

    context_dim = 0 if args.no_context else len(CONTEXT_COLUMNS)
    logger.info(
        "Dataset 3 ready — Train: %d, Val: %d, Test: %d, context_dim: %d, num_classes: %d",
        len(train_ds), len(val_ds), len(test_ds), context_dim, num_classes,
    )
    return train_ds, val_ds, test_ds, vocab, context_dim, num_classes, label_names


# ===========================================================================
# 5.  TRAINING LOOP
# ===========================================================================
def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Train for one full epoch.

    Returns
    -------
    (avg_loss, accuracy) over the epoch.
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, batch in enumerate(dataloader):
        text_ids = batch["text_ids"].to(device)   # [B, seq_len]
        context = batch["context"].to(device)      # [B, C] or [B, 1]
        labels = batch["label"].to(device)         # [B]

        optimizer.zero_grad()

        # Forward pass.
        logits = model(text_ids, context)          # [B, num_classes]

        # CrossEntropyLoss expects logits [B, C] and target [B] (long).
        loss = criterion(logits, labels)
        loss.backward()

        # Gradient clipping to prevent exploding gradients in the LSTM.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)               # [B]
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ===========================================================================
# 6.  VALIDATION / EVALUATION
# ===========================================================================
@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    detailed: bool = False,
    label_names: Optional[List[str]] = None,
) -> Dict:
    """
    Evaluate the model on a dataset split.

    Parameters
    ----------
    detailed : bool
        If True, also compute classification report and confusion matrix
        (intended for the final test evaluation).

    Returns
    -------
    dict with keys: 'loss', 'accuracy', 'f1_macro', and optionally
    'classification_report' and 'confusion_matrix'.
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        text_ids = batch["text_ids"].to(device)
        context = batch["context"].to(device)
        labels = batch["label"].to(device)

        logits = model(text_ids, context)
        loss = criterion(logits, labels)

        running_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    total = len(all_labels)
    avg_loss = running_loss / total
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    result = {"loss": avg_loss, "accuracy": acc, "f1_macro": f1}

    if detailed:
        # Use provided label_names (binary or multiclass); fall back to the
        # historical binary names for backward compatibility.
        target_names = label_names if label_names is not None else ["FAKE (0)", "REAL (1)"]
        num_classes_eval = len(target_names)
        labels_arg = list(range(num_classes_eval))
        result["classification_report"] = classification_report(
            all_labels, all_preds,
            labels=labels_arg, target_names=target_names, zero_division=0,
        )
        result["classification_report_dict"] = classification_report(
            all_labels, all_preds,
            labels=labels_arg, target_names=target_names, zero_division=0,
            output_dict=True,
        )
        result["confusion_matrix"] = confusion_matrix(
            all_labels, all_preds, labels=labels_arg,
        )

    return result


# ===========================================================================
# 7.  FULL TRAINING PROCEDURE WITH EARLY STOPPING
# ===========================================================================
def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[nn.Module, float]:
    """
    Train with AdamW + CrossEntropyLoss + early stopping on val F1-Macro.

    Early stopping
    ──────────────
    We monitor the validation F1-Macro score.  If it does not improve for
    `args.patience` consecutive epochs, training is stopped early and the
    best checkpoint (by val F1) is restored.

    Returns
    -------
    (model with best validation weights loaded, best val F1-macro seen).
    """
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Optional: learning rate scheduler (reduce on plateau).
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_f1 = 0.0
    best_state = None
    epochs_without_improvement = 0

    logger.info("Starting training for up to %d epochs ...", args.epochs)
    logger.info("-" * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # ---- Train ----
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # ---- Validate ----
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss = val_metrics["loss"]
        val_acc = val_metrics["accuracy"]
        val_f1 = val_metrics["f1_macro"]

        # Step the LR scheduler.
        scheduler.step(val_f1)

        elapsed = time.time() - t0

        logger.info(
            "Epoch %02d/%02d | %.1fs | "
            "Train Loss %.4f Acc %.4f | "
            "Val Loss %.4f Acc %.4f F1 %.4f",
            epoch,
            args.epochs,
            elapsed,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_f1,
        )

        # ---- Early stopping check ----
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
            logger.info("  ↑ New best val F1: %.4f — checkpoint saved.", best_f1)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                logger.info(
                    "  Early stopping triggered (patience=%d). Best val F1: %.4f",
                    args.patience,
                    best_f1,
                )
                break

    logger.info("-" * 70)

    # ---- Restore best weights ----
    if best_state is not None:
        model.load_state_dict(best_state)
        logger.info("Best model weights restored (val F1 = %.4f).", best_f1)

    # ---- Save checkpoint to disk ----
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(
        args.save_dir, f"best_model_{_run_tag(args)}.pt"
    )
    torch.save(model.state_dict(), ckpt_path)
    logger.info("Model saved to %s", ckpt_path)

    return model, best_f1


# ===========================================================================
# 8.  MAIN
# ===========================================================================
def _save_metrics_json(args, num_classes, label_names, best_val_f1, test_metrics,
                       class_weights: Optional[List[float]] = None):
    """Write the best run's metrics to results/<run_tag>/metrics.json.

    `_run_tag` includes a `_no_context` suffix when `--no_context` is active
    on D2 or D3, and `_cw` when `--class_weights` is active, so ablation runs
    do not overwrite the baseline.
    """
    out_dir = Path(args.results_dir) / _run_tag(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"

    payload = {
        "dataset": args.dataset,
        "task": args.task,
        "no_context": bool(args.no_context),
        "class_weights": class_weights,
        "num_classes": num_classes,
        "label_names": label_names,
        "best_val_f1_macro": float(best_val_f1),
        "test": {
            "loss": float(test_metrics["loss"]),
            "accuracy": float(test_metrics["accuracy"]),
            "f1_macro": float(test_metrics["f1_macro"]),
            "classification_report": test_metrics["classification_report_dict"],
            "confusion_matrix": test_metrics["confusion_matrix"].tolist(),
        },
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "max_length": args.max_length,
            "min_freq": args.min_freq,
            "max_vocab": args.max_vocab,
            "embed_dim": args.embed_dim,
            "lstm_hidden": args.lstm_hidden,
            "lstm_layers": args.lstm_layers,
            "mlp_hidden": args.mlp_hidden,
            "fusion_hidden": args.fusion_hidden,
            "dropout": args.dropout,
            "no_context": args.no_context,
            "class_weights": bool(args.class_weights),
            "seed": args.seed,
        },
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    logger.info("Best-run metrics saved to %s", out_path)


def main():
    args = parse_args()
    device = setup_environment(args)

    # ---- Load data ----
    if args.dataset == 1:
        train_ds, val_ds, test_ds, vocab, context_dim, num_classes, label_names = load_dataset_1(args)
    elif args.dataset == 2:
        train_ds, val_ds, test_ds, vocab, context_dim, num_classes, label_names = load_dataset_2(args)
    elif args.dataset == 3:
        train_ds, val_ds, test_ds, vocab, context_dim, num_classes, label_names = load_dataset_3(args)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # ---- DataLoaders ----
    # `num_workers` > 0 can speed things up on multi-core CPUs.
    # Pin memory for faster GPU transfer when using CUDA.
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=pin,
    )

    # ---- Build model ----
    model = DualBranchFakeNewsDetector(
        vocab_size=vocab.vocab_size,
        embed_dim=args.embed_dim,
        lstm_hidden_dim=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        context_dim=context_dim,        # 0 for D1, 15 for D2/D3 (unless --no_context)
        mlp_hidden_dim=args.mlp_hidden,
        fusion_hidden=args.fusion_hidden,
        num_classes=num_classes,
        dropout=args.dropout,
    ).to(device)

    # Print architecture summary (useful for thesis appendix).
    logger.info("\n%s", model.summary())

    # ---- Class weights (optional, sklearn 'balanced') ----
    class_weights_tensor: Optional[torch.Tensor] = None
    class_weights_list: Optional[List[float]] = None
    if args.class_weights:
        from sklearn.utils.class_weight import compute_class_weight
        if hasattr(train_ds, "labels"):
            train_label_arr = np.asarray(train_ds.labels)
        else:
            # Subset (e.g., D1 random_split) — pull labels via underlying dataset.
            train_label_arr = np.asarray(
                [train_ds.dataset.labels[i] for i in train_ds.indices]
            )
        classes = np.arange(num_classes)
        weights = compute_class_weight(
            "balanced", classes=classes, y=train_label_arr,
        ).astype(np.float32)
        class_weights_tensor = torch.tensor(weights, device=device)
        class_weights_list = weights.tolist()
        logger.info(
            "Class weights (balanced) per class %s: %s",
            label_names, np.array2string(weights, precision=4),
        )

    # ---- Train ----
    model, best_val_f1 = train_model(
        model, train_loader, val_loader, args, device,
        class_weights=class_weights_tensor,
    )

    # ---- Final evaluation on test set ----
    logger.info("=" * 70)
    logger.info("FINAL EVALUATION ON TEST SET")
    logger.info("=" * 70)

    criterion = nn.CrossEntropyLoss()
    test_metrics = evaluate(
        model, test_loader, criterion, device,
        detailed=True, label_names=label_names,
    )

    logger.info("Test Loss     : %.4f", test_metrics["loss"])
    logger.info("Test Accuracy : %.4f", test_metrics["accuracy"])
    logger.info("Test F1-Macro : %.4f", test_metrics["f1_macro"])
    logger.info("\nClassification Report:\n%s", test_metrics["classification_report"])
    logger.info("Confusion Matrix:\n%s", test_metrics["confusion_matrix"])

    # ---- Persist best metrics for the thesis tables ----
    _save_metrics_json(
        args, num_classes, label_names, best_val_f1, test_metrics,
        class_weights=class_weights_list,
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
