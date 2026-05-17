"""CSV writers, JSON best-config persistence, and final REPORT.md generation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


class CSVAppender:
    """Open a CSV in append mode. Writes header once if the file is new.
    Each `append` call flushes immediately for crash-resistant runs.
    """

    def __init__(self, path: Path, columns: List[str]):
        self.path = Path(path)
        self.columns = list(columns)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.columns)
        if self._is_new:
            self._writer.writeheader()
            self._fh.flush()

    def append(self, row: Dict) -> None:
        unknown = set(row.keys()) - set(self.columns)
        if unknown:
            raise ValueError(f"Unknown columns in row: {sorted(unknown)}")
        # Allow missing keys (filled with empty strings).
        full_row = {c: row.get(c, "") for c in self.columns}
        self._writer.writerow(full_row)
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def fold_already_done(path: Path, *, combo_id: int, fold: int) -> bool:
    """Return True iff a row with matching combo_id and fold exists."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row.get("combo_id", -1)) == combo_id and int(row.get("fold", -1)) == fold:
                return True
    return False


def variant_already_done(path: Path, *, variant: str, fold: int) -> bool:
    """Resume detection for ablation runs."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return False
    with p.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("variant") == variant and int(row.get("fold", -1)) == fold:
                return True
    return False


GS_COLUMNS = [
    "combo_id", "lr", "weight_decay", "lora_r", "fusion_dropout", "fold",
    "accuracy", "precision", "recall", "f1_macro",
    "train_time_sec", "epochs_run", "best_epoch",
]


def summarize_grid_search(csv_path: Path, output_path: Path) -> pd.DataFrame:
    """Compute mean ± std per combo across all folds. Writes summary CSV."""
    df = pd.read_csv(csv_path)
    metric_cols = ["accuracy", "precision", "recall", "f1_macro", "train_time_sec"]
    grouped = df.groupby(["combo_id", "lr", "weight_decay", "lora_r", "fusion_dropout"])
    summary = grouped[metric_cols].agg(["mean", "std"])
    # Flatten the multiindex columns into "metric_mean" / "metric_std".
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(output_path, index=False)
    return summary


def write_best_config(summary: pd.DataFrame, output_path: Path, dataset: str, task: str) -> Dict:
    """Pick the combo with max f1_macro_mean, write best_config.json, return dict."""
    sorted_df = summary.sort_values("f1_macro_mean", ascending=False).reset_index(drop=True)
    best = sorted_df.iloc[0].to_dict()
    payload = {
        "dataset": dataset,
        "task": task,
        "lr": float(best["lr"]),
        "weight_decay": float(best["weight_decay"]),
        "lora_r": int(best["lora_r"]),
        "fusion_dropout": float(best["fusion_dropout"]),
        "selection_metric": "f1_macro_mean",
        "selection_score": float(best["f1_macro_mean"]),
        "all_combos_ranked": sorted_df.to_dict(orient="records"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)
    return payload


ABLATION_COLUMNS = [
    "variant", "fold",
    "accuracy", "precision", "recall", "f1_macro",
    "train_time_sec", "epochs_run",
]


def summarize_ablation(csv_path: Path, output_path: Path) -> pd.DataFrame:
    """Mean ± std per variant. Writes string-formatted summary CSV."""
    df = pd.read_csv(csv_path)
    metric_cols = ["accuracy", "precision", "recall", "f1_macro", "train_time_sec"]
    rows = []
    for variant, sub in df.groupby("variant", sort=False):
        row = {"variant": variant}
        for col in metric_cols:
            mean = sub[col].mean()
            std = sub[col].std(ddof=1) if len(sub) > 1 else 0.0
            decimals = 2 if "time" in col else 4
            row[col] = f"{mean:.{decimals}f} ± {std:.{decimals}f}"
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    return summary


def generate_report(
    output_dir: Path,
    dataset_label: str,
    task: str,
) -> Path:
    """Generate REPORT.md + ablation_f1_chart.png in output_dir."""
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    best = json.loads((output_dir / "best_config.json").read_text(encoding="utf-8"))
    ablation_summary = pd.read_csv(output_dir / "ablation_summary.csv")
    ablation_full = pd.read_csv(output_dir / "ablation.csv")

    # Bar chart: F1-macro mean ± std per variant.
    chart_path = output_dir / "ablation_f1_chart.png"
    variants = ablation_full["variant"].unique().tolist()
    means = [ablation_full[ablation_full["variant"] == v]["f1_macro"].mean() for v in variants]
    stds = [ablation_full[ablation_full["variant"] == v]["f1_macro"].std(ddof=1) if (ablation_full["variant"] == v).sum() > 1 else 0.0 for v in variants]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(variants, means, yerr=stds, capsize=5, color="steelblue")
    ax.set_ylabel("F1-Macro (mean ± std over 5 folds)")
    ax.set_title(f"{dataset_label} / {task} — Ablation results")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(chart_path, dpi=120)
    plt.close(fig)

    # Markdown report.
    report_path = output_dir / "REPORT.md"
    lines = [
        f"# {dataset_label} / {task} — Final Report",
        "",
        "## Best Hyperparameters",
        f"- Learning rate: `{best['lr']}`",
        f"- Weight decay: `{best['weight_decay']}`",
        f"- LoRA rank: `{best['lora_r']}`  (alpha = 2 · r)",
        f"- Fusion dropout: `{best['fusion_dropout']}`",
        f"- Selection score (val F1-macro mean): **{best['selection_score']:.4f}**",
        "",
        "## Ablation Summary",
        ablation_summary.to_markdown(index=False),
        "",
        "## F1-Macro per variant",
        f"![Ablation chart]({chart_path.name})",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
