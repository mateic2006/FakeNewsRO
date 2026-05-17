"""RO-DBN Transformer + LoRA pipeline.

Replaces the BiLSTM text branch of the baseline RO-DBN with a Romanian
BERT-base encoder fine-tuned via LoRA. Keeps the MLP context branch.
Adds 5-fold Cross-Validation, Grid Search hyperparameter tuning, and
Ablation testing on top.

Entry point: `python -m rodbn_transformer.train --help`
"""
