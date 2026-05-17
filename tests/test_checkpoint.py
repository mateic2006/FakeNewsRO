"""Tests for rodbn_transformer/checkpoint.py."""
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from rodbn_transformer.checkpoint import (
    BestModelTracker,
    SAVE_MODEL_FOR_DATASETS,
    CHECKPOINT_FILENAME,
)


def _payload_args(**overrides):
    base = dict(
        val_metrics={"accuracy": 0.8, "precision": 0.8, "recall": 0.8, "f1_macro": 0.8},
        state_dict={"layer.weight": torch.zeros(3)},
        model_name="dumitrescustefan/bert-base-romanian-cased-v1",
        num_classes=2,
        context_dim=15,
        max_length=128,
        task="binary",
        dataset_id=3,
        fold_idx=0,
        label_names=["FAKE", "REAL"],
        hyperparams={"lr": 2e-5, "weight_decay": 0.0, "lora_r": 8,
                     "fusion_dropout": 0.1, "pre_fusion_norm": True},
        scaler=None,
    )
    base.update(overrides)
    return base


def test_tracker_saves_on_first_call(tmp_path: Path):
    t = BestModelTracker(tmp_path / "best_model.pt")
    assert t.best_f1 == -1.0
    saved = t.maybe_save(**_payload_args())
    assert saved is True
    assert (tmp_path / "best_model.pt").exists()
    assert t.best_f1 == 0.8


def test_tracker_overwrites_only_when_beaten(tmp_path: Path):
    t = BestModelTracker(tmp_path / "best.pt")
    t.maybe_save(**_payload_args())
    # Worse F1 → no save
    worse = _payload_args(
        val_metrics={"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1_macro": 0.5},
    )
    assert t.maybe_save(**worse) is False
    assert t.best_f1 == 0.8
    # Equal F1 → no save (strict >)
    equal = _payload_args()
    assert t.maybe_save(**equal) is False
    # Better F1 → save
    better = _payload_args(
        val_metrics={"accuracy": 0.95, "precision": 0.9, "recall": 0.9, "f1_macro": 0.9},
    )
    assert t.maybe_save(**better) is True
    assert t.best_f1 == 0.9


def test_tracker_resume_recovers_previous_best(tmp_path: Path):
    p = tmp_path / "best.pt"
    t1 = BestModelTracker(p)
    t1.maybe_save(**_payload_args(
        val_metrics={"accuracy": 0.85, "precision": 0.85, "recall": 0.85, "f1_macro": 0.85},
    ))
    # New process / new tracker — must re-read the previous best from disk.
    t2 = BestModelTracker(p)
    assert t2.best_f1 == 0.85
    # A worse fold must not overwrite.
    assert t2.maybe_save(**_payload_args(
        val_metrics={"accuracy": 0.6, "precision": 0.6, "recall": 0.6, "f1_macro": 0.6},
    )) is False


def test_payload_contains_inference_fields(tmp_path: Path):
    scaler = StandardScaler()
    scaler.fit(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    t = BestModelTracker(tmp_path / "best.pt")
    t.maybe_save(**_payload_args(context_dim=2, scaler=scaler))

    loaded = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    for key in (
        "state_dict", "model_name", "num_classes", "context_dim", "max_length",
        "task", "dataset_id", "fold_idx", "val_metrics", "label_names",
        "hyperparams", "context_scaler_mean", "context_scaler_scale",
    ):
        assert key in loaded, f"missing key in checkpoint: {key}"
    np.testing.assert_allclose(loaded["context_scaler_mean"], scaler.mean_, rtol=1e-5)
    np.testing.assert_allclose(loaded["context_scaler_scale"], scaler.scale_, rtol=1e-5)


def test_payload_scaler_is_none_for_text_only(tmp_path: Path):
    t = BestModelTracker(tmp_path / "best.pt")
    t.maybe_save(**_payload_args(context_dim=0, scaler=None))
    loaded = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=False)
    assert loaded["context_scaler_mean"] is None
    assert loaded["context_scaler_scale"] is None


def test_save_targets_are_d1_and_d3():
    # Tight contract — the web app contract depends on this.
    assert SAVE_MODEL_FOR_DATASETS == {1, 3}
    assert CHECKPOINT_FILENAME == "best_model.pt"
