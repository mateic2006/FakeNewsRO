"""Tests for rodbn_transformer/data.py helpers."""
import numpy as np
import pandas as pd
import pytest

from rodbn_transformer.data import (
    CONTEXT_COLUMNS,
    encode_labels_binary,
    encode_labels_multiclass,
    extract_context,
    MULTICLASS_LABELS,
)


def test_binary_real_news_is_one():
    out = encode_labels_binary(["real_news", "fake_news", "satire", "real_news"], positive_label="real_news")
    assert out.tolist() == [1, 0, 0, 1]
    assert out.dtype == np.int64


def test_binary_stire_reala_is_one():
    # D2 uses Romanian label
    out = encode_labels_binary(
        ["Știre reală", "Satiră", "Știre reală"],
        positive_label="Știre reală",
    )
    assert out.tolist() == [1, 0, 1]


def test_multiclass_label_set_is_fixed():
    assert MULTICLASS_LABELS == [
        "fake_news",
        "misinformation",
        "propaganda",
        "real_news",
        "satire",
    ]


def test_multiclass_encoding_uses_fixed_order():
    out = encode_labels_multiclass(["satire", "real_news", "fake_news"])
    assert out.tolist() == [4, 3, 0]


def test_multiclass_rejects_unknown_label():
    with pytest.raises(ValueError, match="Unknown label"):
        encode_labels_multiclass(["satire", "Știre reală"])


def test_context_columns_match_baseline():
    # Same 15 columns as the BiLSTM baseline (`dataset.py`).
    assert len(CONTEXT_COLUMNS) == 15
    assert "total_shares" in CONTEXT_COLUMNS
    assert "angry_count" in CONTEXT_COLUMNS


def test_extract_context_fills_nan_and_scales():
    df = pd.DataFrame({
        col: [1.0, 2.0, np.nan, 4.0] for col in CONTEXT_COLUMNS
    })
    matrix, scaler = extract_context(df, fit=True)
    # Shape: 4 rows, 15 cols.
    assert matrix.shape == (4, 15)
    # NaN in row 2 → replaced with 0 → after StandardScaler the row is
    # *some* finite value (not NaN).
    assert not np.isnan(matrix).any()
    # Scaler is fitted (has mean_ attribute).
    assert hasattr(scaler, "mean_")


def test_extract_context_transform_only():
    df_train = pd.DataFrame({c: np.linspace(0, 10, 5) for c in CONTEXT_COLUMNS})
    df_val = pd.DataFrame({c: np.linspace(0, 10, 3) for c in CONTEXT_COLUMNS})
    _, scaler = extract_context(df_train, fit=True)
    matrix_val, scaler2 = extract_context(df_val, scaler=scaler, fit=False)
    # The same scaler object is returned.
    assert scaler is scaler2
    assert matrix_val.shape == (3, 15)


@pytest.mark.network
def test_load_d1_binary_returns_expected_shapes():
    from rodbn_transformer.data import load_data
    bundle = load_data(dataset=1, task="binary", csv_path=None)
    assert len(bundle.texts) == len(bundle.labels)
    assert len(bundle.texts) > 4000  # D1 has ~5160 rows
    assert bundle.context is None    # D1 is text-only
    assert bundle.num_classes == 2
    assert bundle.class_weights is None  # not (D2, binary)
    assert bundle.compute_class_weights is False


@pytest.mark.network
def test_load_d1_multiclass_returns_5_classes():
    from rodbn_transformer.data import load_data
    bundle = load_data(dataset=1, task="multiclass", csv_path=None)
    assert bundle.num_classes == 5
    # Labels should cover all 5 integer codes.
    assert set(bundle.labels.tolist()) == {0, 1, 2, 3, 4}


@pytest.mark.network
def test_load_d2_binary_merges_all_splits():
    from rodbn_transformer.data import load_data
    bundle = load_data(dataset=2, task="binary", csv_path=None)
    assert len(bundle.texts) == 627  # 376 + 125 + 126
    assert bundle.context is not None and bundle.context.shape == (627, 15)
    assert bundle.num_classes == 2
    # Class weights are computed per fold (not pre-computed on the full bundle).
    assert bundle.compute_class_weights is True
    assert bundle.class_weights is None


def test_load_d2_multiclass_raises():
    from rodbn_transformer.data import load_data
    with pytest.raises(ValueError, match="D2 multiclass not supported"):
        load_data(dataset=2, task="multiclass", csv_path=None)


def test_load_d3_binary(csv_path):
    from rodbn_transformer.data import load_data
    bundle = load_data(dataset=3, task="binary", csv_path=str(csv_path))
    assert len(bundle.texts) == 762
    assert bundle.context is not None and bundle.context.shape == (762, 15)
    assert bundle.num_classes == 2
    assert bundle.class_weights is None  # not (D2, binary)
    assert bundle.compute_class_weights is False


def test_load_d3_multiclass(csv_path):
    from rodbn_transformer.data import load_data
    bundle = load_data(dataset=3, task="multiclass", csv_path=str(csv_path))
    assert bundle.num_classes == 5
    assert bundle.context is not None and bundle.context.shape == (762, 15)


@pytest.mark.network
def test_hf_fake_news_dataset_with_context_returns_expected_keys():
    from transformers import AutoTokenizer
    from rodbn_transformer.data import HFFakeNewsDataset

    tok = AutoTokenizer.from_pretrained(
        "dumitrescustefan/bert-base-romanian-cased-v1",
        use_fast=True,
    )
    texts = ["Acesta este un text scurt.", "Și încă unul, ceva mai lung."]
    labels = np.array([1, 0], dtype=np.int64)
    context = np.array([[0.1] * 15, [0.2] * 15], dtype=np.float32)

    ds = HFFakeNewsDataset(
        texts=texts, labels=labels, context=context,
        tokenizer=tok, max_length=64,
    )
    assert len(ds) == 2
    sample = ds[0]
    assert set(sample.keys()) == {"input_ids", "attention_mask", "context", "label"}
    assert sample["input_ids"].shape == (64,)
    assert sample["attention_mask"].shape == (64,)
    assert sample["context"].shape == (15,)
    assert int(sample["label"]) == 1


@pytest.mark.network
def test_hf_fake_news_dataset_without_context_returns_zero_vector():
    from transformers import AutoTokenizer
    from rodbn_transformer.data import HFFakeNewsDataset

    tok = AutoTokenizer.from_pretrained(
        "dumitrescustefan/bert-base-romanian-cased-v1",
        use_fast=True,
    )
    ds = HFFakeNewsDataset(
        texts=["Test."], labels=np.array([0], dtype=np.int64),
        context=None, tokenizer=tok, max_length=32,
    )
    sample = ds[0]
    assert sample["context"].shape == (1,)
    assert float(sample["context"][0]) == 0.0
