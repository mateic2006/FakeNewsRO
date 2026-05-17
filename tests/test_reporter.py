"""Tests for rodbn_transformer/reporter.py."""
import csv
from pathlib import Path

from rodbn_transformer.reporter import CSVAppender, fold_already_done


def test_csv_appender_writes_header_once(tmp_path: Path):
    f = tmp_path / "out.csv"
    cols = ["combo_id", "fold", "f1_macro"]
    a = CSVAppender(f, cols)
    a.append({"combo_id": 0, "fold": 0, "f1_macro": 0.7})
    a.close()
    a2 = CSVAppender(f, cols)  # re-open
    a2.append({"combo_id": 0, "fold": 1, "f1_macro": 0.8})
    a2.close()
    rows = list(csv.DictReader(f.open()))
    assert len(rows) == 2
    assert rows[0]["fold"] == "0"
    assert rows[1]["fold"] == "1"


def test_csv_appender_rejects_unknown_keys(tmp_path: Path):
    import pytest
    f = tmp_path / "out.csv"
    a = CSVAppender(f, ["a", "b"])
    with pytest.raises(ValueError):
        a.append({"a": 1, "b": 2, "c": 3})


def test_fold_already_done_detects_existing_row(tmp_path: Path):
    f = tmp_path / "out.csv"
    cols = ["combo_id", "fold", "f1_macro"]
    a = CSVAppender(f, cols)
    a.append({"combo_id": 3, "fold": 2, "f1_macro": 0.8})
    a.close()
    assert fold_already_done(f, combo_id=3, fold=2)
    assert not fold_already_done(f, combo_id=3, fold=3)
    assert not fold_already_done(f, combo_id=4, fold=2)


def test_fold_already_done_returns_false_for_missing_file(tmp_path: Path):
    f = tmp_path / "missing.csv"
    assert not fold_already_done(f, combo_id=0, fold=0)


def test_summarize_grid_search_handles_partial_data(tmp_path: Path):
    from rodbn_transformer.reporter import GS_COLUMNS, summarize_grid_search, CSVAppender

    f = tmp_path / "grid_search.csv"
    a = CSVAppender(f, GS_COLUMNS)
    for fold in range(5):
        a.append({
            "combo_id": 0, "lr": 2e-5, "weight_decay": 0.0, "lora_r": 8, "fusion_dropout": 0.1,
            "fold": fold,
            "accuracy": 0.7 + 0.01 * fold,
            "precision": 0.65, "recall": 0.66, "f1_macro": 0.65,
            "train_time_sec": 30.0, "epochs_run": 3, "best_epoch": 2,
        })
    a.close()
    summary = summarize_grid_search(f, tmp_path / "summary.csv")
    assert len(summary) == 1
    assert "f1_macro_mean" in summary.columns
    assert "f1_macro_std" in summary.columns


def test_write_best_config_picks_max_f1(tmp_path: Path):
    from rodbn_transformer.reporter import GS_COLUMNS, summarize_grid_search, write_best_config, CSVAppender

    f = tmp_path / "grid_search.csv"
    a = CSVAppender(f, GS_COLUMNS)
    # Combo 0: low f1
    for fold in range(5):
        a.append({
            "combo_id": 0, "lr": 2e-5, "weight_decay": 0.0, "lora_r": 8, "fusion_dropout": 0.1, "fold": fold,
            "accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_macro": 0.5,
            "train_time_sec": 1.0, "epochs_run": 1, "best_epoch": 1,
        })
    # Combo 1: high f1
    for fold in range(5):
        a.append({
            "combo_id": 1, "lr": 5e-5, "weight_decay": 0.01, "lora_r": 16, "fusion_dropout": 0.3, "fold": fold,
            "accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1_macro": 0.9,
            "train_time_sec": 1.0, "epochs_run": 1, "best_epoch": 1,
        })
    a.close()
    summary = summarize_grid_search(f, tmp_path / "summary.csv")
    best = write_best_config(summary, tmp_path / "best.json", "ds_test", "binary")
    assert best["lr"] == 5e-5
    assert best["weight_decay"] == 0.01
    assert best["lora_r"] == 16
    assert best["fusion_dropout"] == 0.3
    assert best["selection_score"] == 0.9


def test_ablation_variants_d1_has_2_variants():
    from rodbn_transformer.ablation import ABLATION_VARIANTS
    assert len(ABLATION_VARIANTS[1]) == 2
    assert {v["name"] for v in ABLATION_VARIANTS[1]} == {"full", "no_lora"}


def test_ablation_variants_d2_d3_have_4_variants():
    from rodbn_transformer.ablation import ABLATION_VARIANTS
    for ds in (2, 3):
        names = {v["name"] for v in ABLATION_VARIANTS[ds]}
        assert names == {"full", "no_context", "no_lora", "no_fusion_norm"}


def test_no_fusion_norm_variant_disables_pre_fusion_norm():
    from rodbn_transformer.ablation import ABLATION_VARIANTS
    for ds in (2, 3):
        variants = {v["name"]: v for v in ABLATION_VARIANTS[ds]}
        assert variants["no_fusion_norm"]["pre_fusion_norm"] is False
        assert variants["no_fusion_norm"]["use_lora"] is True
        assert variants["no_fusion_norm"]["use_context"] is True
        # All other variants keep pre_fusion_norm on (it is the default arch).
        for name in ("full", "no_context", "no_lora"):
            assert variants[name]["pre_fusion_norm"] is True


def test_generate_report_writes_md_and_png(tmp_path: Path):
    from rodbn_transformer.reporter import (
        GS_COLUMNS, ABLATION_COLUMNS, CSVAppender,
        summarize_grid_search, write_best_config, summarize_ablation,
        generate_report,
    )

    # Stage 1: minimal grid_search.csv → best_config.json.
    gs_csv = tmp_path / "grid_search.csv"
    a = CSVAppender(gs_csv, GS_COLUMNS)
    for fold in range(5):
        a.append({
            "combo_id": 0, "lr": 2e-5, "weight_decay": 0.0, "lora_r": 8, "fusion_dropout": 0.1, "fold": fold,
            "accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1_macro": 0.8,
            "train_time_sec": 1.0, "epochs_run": 1, "best_epoch": 1,
        })
    a.close()
    summary = summarize_grid_search(gs_csv, tmp_path / "grid_search_summary.csv")
    write_best_config(summary, tmp_path / "best_config.json", "ds_test", "binary")

    # Stage 2: minimal ablation.csv → ablation_summary.csv.
    ab_csv = tmp_path / "ablation.csv"
    a2 = CSVAppender(ab_csv, ABLATION_COLUMNS)
    for v in ("full", "no_context", "no_lora"):
        for fold in range(5):
            a2.append({
                "variant": v, "fold": fold,
                "accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1_macro": 0.8,
                "train_time_sec": 1.0, "epochs_run": 1,
            })
    a2.close()
    summarize_ablation(ab_csv, tmp_path / "ablation_summary.csv")

    # Stage 3: generate report.
    report = generate_report(tmp_path, "ds_test", "binary")
    assert report.exists()
    assert (tmp_path / "ablation_f1_chart.png").exists()
    assert "Best Hyperparameters" in report.read_text(encoding="utf-8")
