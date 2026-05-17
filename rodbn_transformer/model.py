"""Model components for the RO-DBN Transformer + LoRA pipeline.

Architecture (see spec section 3):
  text → Romanian BERT (LoRA) → [CLS] pooling → text_repr [B, 768]
  context → MLP → context_repr [B, 64]
  fusion = concat(text_repr, context_repr) → classifier head → logits [B, K]
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel
from peft import LoraConfig, get_peft_model, TaskType
from transformers import logging
logging.set_verbosity_error()

class ContextBranch(nn.Module):
    """MLP for the numerical context features.

    Two hidden blocks following the modern Transformer FFN pattern:
    `Linear → LayerNorm → GELU → Dropout`. Compared to the original
    `Linear → ReLU → Dropout` baseline:
      • LayerNorm stabilizes activations across folds and small batches,
      • GELU matches BERT's activation choice for the text branch.
    Output dim equals `mlp_hidden_dim`.
    """

    def __init__(self, context_dim: int, mlp_hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(context_dim, mlp_hidden_dim),
            nn.LayerNorm(mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.LayerNorm(mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_dim = mlp_hidden_dim

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        return self.mlp(context)


class TransformerTextBranch(nn.Module):
    """Romanian BERT encoder with optional LoRA adapters.

    use_lora=True  → LoRA on query/value projections; encoder otherwise frozen
                     by `peft` automatically (only LoRA params are trainable).
    use_lora=False → entire encoder frozen (no gradient through any param).
                     Used for the `--no_lora` ablation variant.

    Output: [CLS] token of last hidden state, shape [B, hidden_size].
    """

    def __init__(
        self,
        model_name: str,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules=("query", "value"),
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)

        if use_lora:
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(target_modules),
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
            self.encoder = get_peft_model(self.encoder, cfg)
        else:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.use_lora = use_lora
        self.output_dim = self._get_hidden_size()

    def _get_hidden_size(self) -> int:
        # peft wraps the model; unwrap if necessary.
        m = self.encoder
        if hasattr(m, "base_model"):
            m = m.base_model
        if hasattr(m, "config") and hasattr(m.config, "hidden_size"):
            return m.config.hidden_size
        # Final fallback for peft wrapping levels.
        return m.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # last_hidden_state: [B, S, H]; take [CLS] = position 0.
        return out.last_hidden_state[:, 0, :]


class TransformerRoDBN(nn.Module):
    """Full dual-branch model: Romanian BERT (LoRA) + MLP context + classifier."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        context_dim: int = 0,
        mlp_hidden_dim: int = 64,
        fusion_hidden: int = 128,
        dropout: float = 0.3,
        fusion_dropout: Optional[float] = None,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.1,
        pre_fusion_norm: bool = True,
    ):
        super().__init__()
        # Default alpha keeps the LoRA scaling factor (alpha / r) constant at 2.
        if lora_alpha is None:
            lora_alpha = 2 * lora_r
        # Fusion-head dropout is decoupled from the context-MLP dropout so the
        # grid search can tune fusion regularization independently.
        if fusion_dropout is None:
            fusion_dropout = dropout

        self.text_branch = TransformerTextBranch(
            model_name=model_name,
            use_lora=use_lora,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        self.use_context = context_dim > 0
        if self.use_context:
            self.context_branch = ContextBranch(
                context_dim=context_dim,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout,
            )
            fusion_in = self.text_branch.output_dim + self.context_branch.output_dim
        else:
            self.context_branch = None
            fusion_in = self.text_branch.output_dim

        # Per-branch LayerNorm before concatenation. Equalizes magnitudes
        # between the BERT [CLS] representation (~768/1024 dims, BERT-internal
        # statistics) and the small context MLP output (64 dims) so the
        # classifier head does not collapse onto the dominant text branch.
        # Disabled by the `no_fusion_norm` ablation variant.
        self.pre_fusion_norm = pre_fusion_norm
        if pre_fusion_norm:
            self.text_norm = nn.LayerNorm(self.text_branch.output_dim)
            self.context_norm = (
                nn.LayerNorm(self.context_branch.output_dim) if self.use_context else None
            )
        else:
            self.text_norm = None
            self.context_norm = None

        self.classifier = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.GELU(),
            nn.Dropout(fusion_dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self._fusion_in = fusion_in
        self.num_classes = num_classes

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_repr = self.text_branch(input_ids, attention_mask)  # [B, H]
        if self.pre_fusion_norm:
            text_repr = self.text_norm(text_repr)
        if self.use_context and context is not None:
            ctx_repr = self.context_branch(context)              # [B, 64]
            if self.pre_fusion_norm:
                ctx_repr = self.context_norm(ctx_repr)
            fused = torch.cat([text_repr, ctx_repr], dim=1)      # [B, H+64]
        else:
            fused = text_repr
        return self.classifier(fused)                            # [B, K]

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_all(self) -> int:
        return sum(p.numel() for p in self.parameters())
