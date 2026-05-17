"""End-to-end smoke tests for the RO-DBN Transformer pipeline."""
import subprocess
import sys
from pathlib import Path


def test_cli_d2_multiclass_errors_clearly(repo_root: Path):
    result = subprocess.run(
        [sys.executable, "-m", "rodbn_transformer.train", "--dataset", "2", "--task", "multiclass"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    combined = (result.stdout + result.stderr).lower()
    assert "d2 multiclass not supported" in combined


def test_cli_help_succeeds(repo_root: Path):
    result = subprocess.run(
        [sys.executable, "-m", "rodbn_transformer.train", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0
    assert "--dataset" in result.stdout
    assert "--task" in result.stdout


import shutil
import json

import pytest


@pytest.mark.slow
@pytest.mark.network
def test_e2e_d3_binary_minimal(tmp_path: Path, repo_root: Path):
    """Run a tiny end-to-end pipeline on D3 binary to verify wiring.

    Uses 1 combo (the first), 2 folds (we patch n_splits via env), 1 epoch.
    Expected total runtime: ~3-5 minutes on a consumer 8GB GPU.
    """
    # Copy the CSV to the tmp dir so that --csv_path is local.
    csv_src = repo_root / "mapped_dataset.csv"
    if not csv_src.exists():
        pytest.skip("mapped_dataset.csv not found at repo root")
    csv_dst = tmp_path / "mapped_dataset.csv"
    shutil.copy(csv_src, csv_dst)

    output_dir = tmp_path / "results"
    # Run with a reduced budget by importing and calling directly (env vars
    # for grid trimming would be cleaner but more code — direct call works).
    import torch
    from rodbn_transformer.data import load_data
    from rodbn_transformer.grid_search import run_grid_search
    from rodbn_transformer.ablation import run_ablation
    from rodbn_transformer.reporter import generate_report
    from unittest.mock import patch

    # Patch the grid function to return only 1 combo for the test.
    def mock_get_param_grid():
        return [{"lr": 5e-5, "weight_decay": 0.0, "lora_r": 8, "fusion_dropout": 0.1}]

    with patch('rodbn_transformer.grid_search._get_param_grid', side_effect=mock_get_param_grid):
        bundle = load_data(dataset=3, task="binary", csv_path=str(csv_dst))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        run_grid_search(
            bundle=bundle, dataset_label="ds3", task="binary",
            output_dir=output_dir / "ds3_binary",
            model_name="dumitrescustefan/bert-base-romanian-cased-v1",
            max_length=128,                # tiny for speed
            per_device_batch_size=8,
            num_epochs=1, patience=1,
            seed=42, device=device, resume=True,
        )
        run_ablation(
            bundle=bundle, dataset_id=3, dataset_label="ds3", task="binary",
            output_dir=output_dir / "ds3_binary",
            model_name="dumitrescustefan/bert-base-romanian-cased-v1",
            max_length=128,
            per_device_batch_size=8,
            num_epochs=1, patience=1,
            seed=42, device=device, resume=True,
        )
        generate_report(output_dir / "ds3_binary", "ds3", "binary")


    # Check all expected artefacts exist.
    out = output_dir / "ds3_binary"
    assert (out / "grid_search.csv").exists()
    assert (out / "grid_search_summary.csv").exists()
    assert (out / "best_config.json").exists()
    assert (out / "ablation.csv").exists()
    assert (out / "ablation_summary.csv").exists()
    assert (out / "REPORT.md").exists()
    assert (out / "ablation_f1_chart.png").exists()

    # Sanity check: best_config has plausible content.
    best = json.loads((out / "best_config.json").read_text(encoding="utf-8"))
    assert best["dataset"] == "ds3"
    assert best["task"] == "binary"
    assert 0.0 <= best["selection_score"] <= 1.0
