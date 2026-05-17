"""CLI entry point for the RO-DBN Transformer + LoRA pipeline.

  python -m rodbn_transformer.train --dataset 3 --task multiclass
  python -m rodbn_transformer.train --all
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from dotenv import load_dotenv

load_dotenv()

from .data import load_data
from .grid_search import run_grid_search
from .ablation import run_ablation
from .reporter import generate_report


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


VALID_COMBINATIONS: List[Tuple[int, str]] = [
    (1, "binary"),
    (1, "multiclass"),
    (2, "binary"),
    (3, "binary"),
    (3, "multiclass"),
]


# Per-model default for --per_device_batch_size. Tuned for a 16 GB GPU
# (Colab T4) with --max_length=512 and AMP enabled. If the user passes
# --per_device_batch_size explicitly, this is ignored.
_DEFAULT_BATCH_PER_MODEL = {
    "dumitrescustefan/bert-base-romanian-cased-v1": 64,
    "readerbench/RoBERT-large": 32,
}
_FALLBACK_BATCH = 32


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RO-DBN Transformer + LoRA pipeline")
    p.add_argument("--dataset", type=int, choices=[1, 2, 3])
    p.add_argument("--task", choices=["binary", "multiclass"])
    p.add_argument("--all", action="store_true",
                   help="Run all 5 (dataset, task) combinations sequentially.")
    p.add_argument("--mode", choices=["grid_search", "ablation", "all"], default="all")
    p.add_argument("--model_name", default="dumitrescustefan/bert-base-romanian-cased-v1",
                   help="HF model name. Known: "
                        "'dumitrescustefan/bert-base-romanian-cased-v1' (default), "
                        "'readerbench/RoBERT-large'.")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--per_device_batch_size", type=int, default=None,
                   help="Effective batch size on the GPU. If omitted, picks "
                        "the model-specific default (64 for bert-base, 32 for "
                        "RoBERT-large; 32 fallback otherwise).")
    p.add_argument("--num_epochs", type=int, default=5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", default="results")
    p.add_argument("--csv_path", default="mapped_dataset.csv")
    p.add_argument("--skip_grid_search", action="store_true")
    p.add_argument("--skip_ablation", action="store_true")
    p.add_argument("--no_resume", dest="resume", action="store_false", default=True)
    return p.parse_args()


def _validate(args: argparse.Namespace) -> None:
    if not args.all and (args.dataset is None or args.task is None):
        raise SystemExit("Must specify --dataset and --task (or --all).")
    if args.dataset == 2 and args.task == "multiclass":
        raise SystemExit(
            "D2 multiclass not supported (skipped per design — see spec section 2.1)."
        )


def _resolve_batch_size(args: argparse.Namespace) -> int:
    if args.per_device_batch_size is not None:
        return args.per_device_batch_size
    bs = _DEFAULT_BATCH_PER_MODEL.get(args.model_name, _FALLBACK_BATCH)
    logger.info("Using model-default per_device_batch_size=%d for %s", bs, args.model_name)
    return bs


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    logger.warning("CUDA not available — falling back to CPU. Training will be VERY slow.")
    return torch.device("cpu")


def run_one(dataset: int, task: str, args: argparse.Namespace, device: torch.device) -> None:
    label = f"ds{dataset}"
    output_dir = Path(args.output_dir) / f"{label}_{task}"
    per_device_batch_size = _resolve_batch_size(args)
    logger.info("=" * 70)
    logger.info("Starting %s / %s → %s", label, task, output_dir)
    logger.info("=" * 70)

    bundle = load_data(dataset=dataset, task=task, csv_path=args.csv_path)
    logger.info("Loaded %d samples, num_classes=%d, has_context=%s, class_weights=%s",
                len(bundle.texts), bundle.num_classes,
                bundle.context is not None, bundle.class_weights is not None)

    if args.mode in ("grid_search", "all") and not args.skip_grid_search:
        run_grid_search(
            bundle=bundle,
            dataset_label=label,
            task=task,
            output_dir=output_dir,
            model_name=args.model_name,
            max_length=args.max_length,
            per_device_batch_size=per_device_batch_size,
            num_epochs=args.num_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            resume=args.resume,
        )
    if args.mode in ("ablation", "all") and not args.skip_ablation:
        run_ablation(
            bundle=bundle,
            dataset_id=dataset,
            dataset_label=label,
            task=task,
            output_dir=output_dir,
            model_name=args.model_name,
            max_length=args.max_length,
            per_device_batch_size=per_device_batch_size,
            num_epochs=args.num_epochs,
            patience=args.patience,
            seed=args.seed,
            device=device,
            resume=args.resume,
        )
        # Report.md only makes sense after ablation completes.
        generate_report(output_dir, label, task)


def main() -> None:
    args = parse_args()
    _validate(args)
    device = _device()

    if args.all:
        for dataset, task in VALID_COMBINATIONS:
            run_one(dataset, task, args, device)
    else:
        run_one(args.dataset, args.task, args, device)


if __name__ == "__main__":
    main()
