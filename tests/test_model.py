"""Tests for rodbn_transformer/model.py."""
import pytest
import torch

from rodbn_transformer.model import ContextBranch


def test_context_branch_forward_shape():
    branch = ContextBranch(context_dim=15, mlp_hidden_dim=64, dropout=0.3)
    x = torch.randn(4, 15)
    out = branch(x)
    assert out.shape == (4, 64)
    assert branch.output_dim == 64


def test_context_branch_zero_context_dim_disabled_externally():
    # ContextBranch itself only handles >0 dim; the wrapper model handles
    # the 0-dim case by skipping the branch.
    branch = ContextBranch(context_dim=15, mlp_hidden_dim=32, dropout=0.0)
    assert branch.output_dim == 32


def test_context_branch_uses_layernorm_and_gelu():
    import torch.nn as nn
    branch = ContextBranch(context_dim=15, mlp_hidden_dim=64, dropout=0.0)
    module_types = {type(m) for m in branch.mlp}
    assert nn.LayerNorm in module_types
    assert nn.GELU in module_types
    assert nn.ReLU not in module_types


@pytest.mark.network
def test_transformer_text_branch_with_lora_returns_768():
    from rodbn_transformer.model import TransformerTextBranch
    branch = TransformerTextBranch(
        model_name="dumitrescustefan/bert-base-romanian-cased-v1",
        use_lora=True,
        lora_r=8, lora_alpha=16, lora_dropout=0.1,
    )
    input_ids = torch.randint(0, 1000, (2, 32))
    attn = torch.ones(2, 32, dtype=torch.long)
    out = branch(input_ids, attn)
    assert out.shape == (2, 768)
    # Trainable params: only LoRA + LayerNorm should be ≪ total.
    trainable = sum(p.numel() for p in branch.parameters() if p.requires_grad)
    total = sum(p.numel() for p in branch.parameters())
    assert trainable < 0.05 * total  # <5% trainable


@pytest.mark.network
def test_transformer_text_branch_frozen_has_zero_trainable():
    from rodbn_transformer.model import TransformerTextBranch
    branch = TransformerTextBranch(
        model_name="dumitrescustefan/bert-base-romanian-cased-v1",
        use_lora=False,
    )
    trainable = sum(p.numel() for p in branch.parameters() if p.requires_grad)
    assert trainable == 0


@pytest.mark.network
def test_transformer_rodbn_with_context_outputs_logits():
    from rodbn_transformer.model import TransformerRoDBN
    model = TransformerRoDBN(
        model_name="dumitrescustefan/bert-base-romanian-cased-v1",
        num_classes=5,
        context_dim=15,
        use_lora=True,
    )
    input_ids = torch.randint(0, 1000, (2, 32))
    attn = torch.ones(2, 32, dtype=torch.long)
    ctx = torch.randn(2, 15)
    logits = model(input_ids, attn, ctx)
    assert logits.shape == (2, 5)


@pytest.mark.network
def test_transformer_rodbn_without_context_outputs_logits():
    from rodbn_transformer.model import TransformerRoDBN
    model = TransformerRoDBN(
        model_name="dumitrescustefan/bert-base-romanian-cased-v1",
        num_classes=2,
        context_dim=0,
        use_lora=True,
    )
    input_ids = torch.randint(0, 1000, (2, 32))
    attn = torch.ones(2, 32, dtype=torch.long)
    # context not used when context_dim=0; pass anything.
    dummy = torch.zeros(2, 1)
    logits = model(input_ids, attn, dummy)
    assert logits.shape == (2, 2)
