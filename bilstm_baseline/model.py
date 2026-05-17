"""
model.py — Dual-Branch Neural Network for Fake News Detection
==============================================================
Bachelor's Thesis: Fake News Detection in Romanian
Architecture: Dual-Branch Neural Network (BiLSTM + MLP Fusion)

Network overview (ASCII diagram for the thesis)
────────────────────────────────────────────────

     Input text (token IDs)          Input context (numerical vector)
           │                                    │
    ┌──────▼──────┐                    ┌────────▼────────┐
    │  Embedding   │                    │   Linear + ReLU │
    │  (V × E)     │                    │   + Dropout      │
    └──────┬──────┘                    │   Linear + ReLU │
           │                            │   + Dropout      │
    ┌──────▼──────┐                    └────────┬────────┘
    │  Bi-LSTM     │                             │
    │  (E → 2H)    │                      context_embed
    └──────┬──────┘                      [batch, mlp_out]
           │                                    │
     extract repr.                              │
     [batch, 2H]                                │
           │                                    │
           └──────────┐     ┌───────────────────┘
                      ▼     ▼
              ┌───────────────────┐
              │  Concatenate       │  ← Fusion Layer
              │  [batch, 2H + mlp] │
              └────────┬──────────┘
                       │
              ┌────────▼──────────┐
              │  FC + ReLU + Drop  │  ← Classification Head
              │  FC → 2 logits     │
              └────────┬──────────┘
                       │
                   predictions

Dimension Legend
────────────────
  V = vocab_size        (number of unique tokens incl. <PAD>, <UNK>)
  E = embed_dim         (word embedding dimensionality, e.g. 128)
  H = lstm_hidden_dim   (LSTM hidden size *per direction*, e.g. 128)
  C = context_dim       (number of numerical features, e.g. 15 or 0)
  M = mlp_hidden_dim    (hidden size inside the MLP branch)
  F = fusion_dim        (hidden size inside the classification head)
"""

import torch
import torch.nn as nn
from typing import Optional


# ===========================================================================
# 1.  TEXT BRANCH — Bidirectional LSTM
# ===========================================================================
class TextBranch(nn.Module):
    """
    Processes a batch of padded token-index sequences through:
        Embedding → Bi-LSTM → representation extraction.

    The representation extraction strategy is **concatenation of the final
    forward and backward hidden states** (h_n).  This is the most common
    baseline approach for document classification with RNNs.

    Alternative strategies (commented out but easy to swap):
        • Global Max Pooling over all timesteps.
        • Global Average Pooling over all timesteps.
        • Attention-weighted sum of hidden states.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        lstm_hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        """
        Parameters
        ----------
        vocab_size      : V — total tokens in the vocabulary.
        embed_dim       : E — dimensionality of learned word embeddings.
        lstm_hidden_dim : H — hidden size *per direction* of the LSTM.
                          Because bidirectional=True the actual output at each
                          timestep has size 2H.
        num_layers      : number of stacked LSTM layers (depth).
        dropout         : dropout applied between LSTM layers and after
                          the embedding.
        pad_idx         : index of the <PAD> token; its embedding is frozen
                          to the zero vector so padding does not affect the
                          learned representations.
        """
        super().__init__()

        self.lstm_hidden_dim = lstm_hidden_dim
        self.num_layers = num_layers

        # ---- Embedding Layer ----
        # Input:  [batch, seq_len]  (LongTensor of token indices)
        # Output: [batch, seq_len, E]
        # `padding_idx=pad_idx` ensures the <PAD> embedding stays all-zeros
        # and does not receive gradient updates.
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )

        # Dropout applied to embeddings before feeding into the LSTM.
        self.embed_dropout = nn.Dropout(dropout)

        # ---- Bidirectional LSTM ----
        # Input:  [batch, seq_len, E]
        # Output:
        #   output — [batch, seq_len, 2H]  (concatenated forward + backward)
        #   h_n    — [2 * num_layers, batch, H]   (final hidden state)
        #   c_n    — [2 * num_layers, batch, H]   (final cell state)
        #
        # IMPORTANT DIMENSION NOTE (for the thesis):
        # ──────────────────────────────────────────
        # Because `bidirectional=True`, the LSTM doubles the last dimension
        # of `output` to 2H.  The hidden state tensor h_n has its *first*
        # dimension doubled: it interleaves forward and backward states as
        #   h_n[0] = forward  layer-0 final hidden state
        #   h_n[1] = backward layer-0 final hidden state
        #   h_n[2] = forward  layer-1 final hidden state
        #   h_n[3] = backward layer-1 final hidden state
        #   ...
        # To get the last layer's representation we take h_n[-2] (forward)
        # and h_n[-1] (backward) and concatenate them → shape [batch, 2H].
        self.lstm = nn.LSTM(
            input_size=embed_dim,          # E
            hidden_size=lstm_hidden_dim,   # H  (per direction)
            num_layers=num_layers,
            batch_first=True,              # expects [batch, seq, feature]
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output dimensionality of this branch = 2H (forward H + backward H).
        self.output_dim = lstm_hidden_dim * 2

    def forward(self, text_ids: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        text_ids : LongTensor [batch, seq_len]
            Padded integer token indices.

        Returns
        -------
        FloatTensor [batch, 2H]
            Document-level representation from the Bi-LSTM.

        Dimension trace (example: batch=32, seq_len=512, E=128, H=128):
        ─────────────────────────────────────────────────────────────────
        text_ids         : [32, 512]
        embedded         : [32, 512, 128]       after Embedding
        lstm_output      : [32, 512, 256]       after Bi-LSTM (2H = 256)
        h_n              : [4, 32, 128]         (2 directions × 2 layers)
        h_forward        : [32, 128]            h_n[-2]
        h_backward       : [32, 128]            h_n[-1]
        text_repr        : [32, 256]            cat(h_forward, h_backward)
        """
        # Step 1: Embed token indices → dense vectors.
        # [batch, seq_len] → [batch, seq_len, E]
        embedded = self.embed_dropout(self.embedding(text_ids))

        # Step 2: Pass through Bi-LSTM.
        # lstm_output: [batch, seq_len, 2H]
        # h_n:         [2 * num_layers, batch, H]
        lstm_output, (h_n, c_n) = self.lstm(embedded)

        # Step 3: Extract the final hidden states of the *last LSTM layer*.
        # h_n is laid out as [layer0_fwd, layer0_bwd, layer1_fwd, layer1_bwd, ...]
        # Last forward  hidden state: h_n[-2] → shape [batch, H]
        # Last backward hidden state: h_n[-1] → shape [batch, H]
        h_forward = h_n[-2]   # [batch, H]
        h_backward = h_n[-1]  # [batch, H]

        # Step 4: Concatenate → [batch, 2H]
        text_repr = torch.cat([h_forward, h_backward], dim=1)

        # ─── ALTERNATIVE: Global Max Pooling ───
        # Uncomment the two lines below (and comment Steps 3–4 above) to use
        # max pooling over all timesteps instead of the final hidden state.
        #
        #   # lstm_output shape: [batch, seq_len, 2H]
        #   text_repr, _ = lstm_output.max(dim=1)  # [batch, 2H]
        #
        # Max pooling captures the strongest activation for each hidden
        # dimension regardless of *where* in the sequence it occurred.  This
        # can be more robust for long documents where information is spread
        # throughout the text rather than concentrated at the end.
        # ────────────────────────────────────────

        return text_repr  # [batch, 2H]


# ===========================================================================
# 2.  CONTEXT / METADATA BRANCH — Feed-Forward MLP
# ===========================================================================
class ContextBranch(nn.Module):
    """
    Processes a vector of normalised numerical features through a small
    feed-forward network (Multi-Layer Perceptron).

    Architecture
    ------------
    Linear(context_dim → mlp_hidden) → ReLU → Dropout
    Linear(mlp_hidden → mlp_hidden)  → ReLU → Dropout

    The MLP learns non-linear interactions between the social-engagement
    signals (shares, likes, comments) and article metadata (word count,
    linking domains) that may be indicative of fake vs. real news.
    """

    def __init__(
        self,
        context_dim: int,
        mlp_hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        """
        Parameters
        ----------
        context_dim    : C — number of input numerical features (e.g. 15).
        mlp_hidden_dim : M — hidden layer width.
        dropout        : dropout probability.
        """
        super().__init__()

        self.mlp = nn.Sequential(
            # Layer 1: [batch, C] → [batch, M]
            nn.Linear(context_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            # Layer 2: [batch, M] → [batch, M]
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Output dimensionality of this branch.
        self.output_dim = mlp_hidden_dim

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        context : FloatTensor [batch, C]

        Returns
        -------
        FloatTensor [batch, M]

        Dimension trace (example: batch=32, C=15, M=64):
        ─────────────────────────────────────────────────
        context       : [32, 15]
        after layer 1 : [32, 64]
        after layer 2 : [32, 64]   ← context_embed
        """
        return self.mlp(context)  # [batch, M]


# ===========================================================================
# 3.  DUAL-BRANCH FUSION MODEL
# ===========================================================================
class DualBranchFakeNewsDetector(nn.Module):
    """
    Full model combining the TextBranch (Bi-LSTM) and ContextBranch (MLP)
    through late fusion (concatenation) followed by a classification head.

    When `context_dim == 0` (Dataset 1, text-only), the MLP branch is
    disabled entirely and the classification head receives only the Bi-LSTM
    output.  This avoids wasting parameters on a dummy input.

    Parameters
    ----------
    vocab_size      : V
    embed_dim       : E (default 128)
    lstm_hidden_dim : H (default 128)
    lstm_layers     : number of stacked LSTM layers (default 2)
    context_dim     : C — set to 0 to disable the metadata branch.
    mlp_hidden_dim  : M (default 64)
    fusion_hidden   : F — width of the FC layer in the classification head.
    num_classes     : output logits (2 for binary: FAKE / REAL).
    dropout         : dropout probability used throughout.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 2,
        context_dim: int = 0,
        mlp_hidden_dim: int = 64,
        fusion_hidden: int = 128,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ---- Branch 1: Text (always active) ----
        self.text_branch = TextBranch(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            lstm_hidden_dim=lstm_hidden_dim,
            num_layers=lstm_layers,
            dropout=dropout,
        )

        # ---- Branch 2: Context (only when context_dim > 0) ----
        self.use_context = context_dim > 0
        if self.use_context:
            self.context_branch = ContextBranch(
                context_dim=context_dim,
                mlp_hidden_dim=mlp_hidden_dim,
                dropout=dropout,
            )
            # Fusion input = text output (2H) + context output (M)
            fusion_input_dim = self.text_branch.output_dim + self.context_branch.output_dim
        else:
            self.context_branch = None
            # No context → fusion input = text output (2H) only
            fusion_input_dim = self.text_branch.output_dim

        # ---- Fusion + Classification Head ----
        # Concatenated vector → FC → ReLU → Dropout → FC → logits
        #
        # DIMENSION TRACE (with context, H=128, M=64, F=128):
        # ─────────────────────────────────────────────────────
        # text_repr     : [batch, 256]       (2H)
        # context_embed : [batch, 64]        (M)
        # fused         : [batch, 320]       (2H + M = 256 + 64)
        # after FC1     : [batch, 128]       (F)
        # logits        : [batch, 2]         (num_classes)
        #
        # DIMENSION TRACE (without context, H=128):
        # ──────────────────────────────────────────
        # text_repr     : [batch, 256]       (2H)
        # fused         : [batch, 256]       (= 2H, no concatenation)
        # after FC1     : [batch, 128]       (F)
        # logits        : [batch, 2]
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden),  # [batch, fused] → [batch, F]
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),       # [batch, F] → [batch, num_classes]
        )

        # Log the architecture summary.
        self._fusion_input_dim = fusion_input_dim
        self._num_params = sum(p.numel() for p in self.parameters())

    def forward(
        self,
        text_ids: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the full dual-branch network.

        Parameters
        ----------
        text_ids : LongTensor  [batch, seq_len]
        context  : FloatTensor [batch, C] or None

        Returns
        -------
        logits : FloatTensor [batch, num_classes]
            Raw (unnormalised) class scores.  Apply softmax or argmax
            externally for probabilities / predictions.

        Complete dimension walkthrough
        ──────────────────────────────
        Given: batch=32, seq_len=512, E=128, H=128, C=15, M=64, F=128

        1. text_ids  [32, 512]
              │
              ▼
           TextBranch.forward()
              Embedding:   [32, 512] → [32, 512, 128]   (E=128)
              Bi-LSTM:     [32, 512, 128] → output [32, 512, 256]
                                           → h_n   [4, 32, 128]
              Concat h_n:  [32, 128] ⊕ [32, 128] → text_repr [32, 256]

        2. context   [32, 15]
              │
              ▼
           ContextBranch.forward()
              Linear+ReLU: [32, 15]  → [32, 64]
              Linear+ReLU: [32, 64]  → context_embed [32, 64]

        3. Fusion
              cat(text_repr, context_embed) → fused [32, 320]

        4. Classification Head
              Linear+ReLU: [32, 320] → [32, 128]
              Linear:      [32, 128] → logits [32, 2]
        """
        # ---- Branch 1: Text ----
        text_repr = self.text_branch(text_ids)  # [batch, 2H]

        # ---- Branch 2: Context (if available) ----
        if self.use_context and context is not None:
            context_embed = self.context_branch(context)  # [batch, M]
            # ---- Fusion: Concatenate along feature dimension ----
            fused = torch.cat([text_repr, context_embed], dim=1)  # [batch, 2H + M]
        else:
            # Text-only mode: skip concatenation.
            fused = text_repr  # [batch, 2H]

        # ---- Classification Head ----
        logits = self.classifier(fused)  # [batch, num_classes]
        return logits

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def summary(self) -> str:
        """Human-readable model summary (useful for thesis appendix)."""
        lines = [
            "=" * 60,
            "DualBranchFakeNewsDetector — Architecture Summary",
            "=" * 60,
            f"  Text Branch (Bi-LSTM):",
            f"    Embedding dim (E)      : {self.text_branch.embedding.embedding_dim}",
            f"    LSTM hidden (H)        : {self.text_branch.lstm_hidden_dim}",
            f"    LSTM layers            : {self.text_branch.num_layers}",
            f"    Bidirectional          : True",
            f"    Text output dim (2H)   : {self.text_branch.output_dim}",
        ]
        if self.use_context:
            lines += [
                f"  Context Branch (MLP):",
                f"    Input features (C)     : {self.context_branch.mlp[0].in_features}",
                f"    MLP hidden (M)         : {self.context_branch.output_dim}",
                f"    Context output dim     : {self.context_branch.output_dim}",
            ]
        else:
            lines.append("  Context Branch: DISABLED (context_dim=0)")
        lines += [
            f"  Fusion input dim         : {self._fusion_input_dim}",
            f"  Classification head      : {self._fusion_input_dim} → "
            f"{self.classifier[0].out_features} → {self.classifier[3].out_features}",
            f"  Total trainable params   : {self.count_parameters():,}",
            "=" * 60,
        ]
        return "\n".join(lines)
