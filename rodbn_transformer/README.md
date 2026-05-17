# RO-DBN Transformer + LoRA

Pipeline-ul principal al proiectului **Fake News Detection for the Romanian Language**.
Înlocuiește ramura BiLSTM a baseline-ului cu un encoder
Transformer **Romanian BERT** fine-tunat eficient prin **LoRA**, și păstrează ramura MLP
pentru context. Pe deasupra rulează **5-fold Stratified Cross-Validation**, **Grid Search**
pentru hiperparametri și **Ablation testing**.

**Encoder-uri suportate** (via `--model_name`):
- `dumitrescustefan/bert-base-romanian-cased-v1` (default; bert-base, hidden 768)
- `readerbench/RoBERT-large` (encoder mai mare, hidden 1024) — implicit cel mai bun pe
  experimentele anterioare ale autorului

Defaultul `--per_device_batch_size` se alege automat în funcție de model: **64** pentru
bert-base, **32** pentru RoBERT-large (fallback 32 pentru orice alt model). Țintă: 15 GB
VRAM (Colab T4) cu `--max_length=512` și AMP activat.

> Pentru contextul general al proiectului, instalare și `.env`, vezi [README-ul rădăcină](../README.md).
> Pentru baseline-ul de comparație, vezi [`../bilstm_baseline/README.md`](../bilstm_baseline/README.md).

## Arhitectură

```
text → BERT RO (+ LoRA pe query/value) → [CLS] → LayerNorm  →  text_repr [B, H]
context (15 features) → MLP (Linear → LN → GELU → Drop) × 2  →  context_repr [B, 64]
context_repr → LayerNorm
                                                                  │
                                                          concat(text, context)
                                                                  │
                                                  Linear → GELU → Dropout(fusion_dropout)
                                                          Linear → logits [B, K]
```

`H = 768` pentru bert-base, `H = 1024` pentru RoBERT-large.

Detalii: [`model.py`](model.py) (`TransformerTextBranch`, `ContextBranch`, `TransformerRoDBN`).

**LoRA.** Adaptoarele se aplică pe `query`/`value` (`lora_dropout=0.1`). Rangul `r` este
tunabil prin Grid Search (`{8, 16}`); `alpha` se scalează automat ca `2 · r` pentru a păstra
factorul LoRA (`alpha / r = 2`) constant. Restul encoder-ului este înghețat — doar parametrii
LoRA, MLP-ul de context, normele și capul de clasificare sunt antrenabili. Varianta `no_lora`
îngheață complet encoder-ul.

**Normalizare.** Ramura context folosește pattern-ul `Linear → LayerNorm → GELU → Dropout`
(stil FFN Transformer) în loc de `Linear → ReLU → Dropout`. În plus, înainte de concatenare,
se aplică un `LayerNorm` separat pe `text_repr` și pe `context_repr` — egalizează
magnitudinile (BERT [CLS] are dim 768/1024 cu statisticile sale interne, iar MLP-ul de
context are dim 64) ca să nu fie capul de fuziune dominat de ramura text. Acest comportament
poate fi dezactivat prin varianta de ablation `no_fusion_norm` (vezi mai jos).

**Fusion dropout.** Dropout-ul de pe capul de fuziune (`fusion_dropout`) este decuplat de
dropout-ul ramurii MLP de context și este tunat separat în Grid Search.

## Pipeline-ul de experimente

Pentru fiecare `(dataset, task)` valid:

1. **Grid Search × 5-fold CV** peste **16 combinații** (`2 × 2 × 2 × 2`):
   - `lr ∈ {2e-5, 5e-5}`
   - `weight_decay ∈ {0.0, 0.01}`
   - `lora_r ∈ {8, 16}` (`lora_alpha = 2 · r` automat)
   - `fusion_dropout ∈ {0.1, 0.3}`
2. **Ablation × 5-fold CV** cu cei mai buni hiperparametri:
   - `full` — BERT + LoRA + context + LayerNorm pre-fuziune (arhitectura completă)
   - `no_context` — fără ramura MLP (doar pe D2/D3)
   - `no_lora` — encoder complet înghețat
   - `no_fusion_norm` — fără LayerNorm pre-fuziune (doar pe D2/D3; măsoară impactul
     egalizării magnitudinilor între `text_repr` și `context_repr`)
3. **Raport** (`REPORT.md`) cu best config + tabel ablation + grafic F1-macro per variantă.

Batch size-ul nu se mai caută în grid — este fixat per rulare prin `--per_device_batch_size`
(default model-aware, vezi mai sus). Selecția "best" e după **F1-macro mean** pe folds.
Greutățile de clase sunt recalculate **per fold** pe splitul de antrenament al fold-ului
respectiv (`compute_class_weights_for_fold`). Toate scrierile CSV sunt **append-only cu
resume integrat** — rerularea sare peste fold-urile/combo-urile deja completate.

## Acoperire experimentală

| Dataset | Binary | Multiclass | Note |
|---|---|---|---|
| **D1** (`mihalca/FakeRO_updated`) | ✓ | ✓ (5 clase) | Text-only → ablation are doar `full` și `no_lora` |
| **D2** (`upb-nlp/ro_fake_news`) | ✓ | — | Multiclass dezechilibrat (10 clase) — skip explicit prin design |
| **D3** (`mapped_dataset.csv`) | ✓ | ✓ (5 clase) | CSV local, partajat cu baseline-ul |

Total: **5 combinații** rulate în `--all`.

## Utilizare

Rulează ca modul Python din root-ul repo-ului:

```bash
# O singură combinație (Grid Search + Ablation + REPORT.md) pe bert-base
python -m rodbn_transformer.train --dataset 3 --task multiclass

# Cu RoBERT-large (batch default ajustat automat la 32)
python -m rodbn_transformer.train --dataset 3 --task multiclass \
    --model_name readerbench/RoBERT-large

# Toate cele 5 combinații
python -m rodbn_transformer.train --all

# Doar Grid Search (fără ablation)
python -m rodbn_transformer.train --dataset 1 --task binary --skip_ablation

# Doar ablation (necesită Grid Search rulat în prealabil)
python -m rodbn_transformer.train --dataset 1 --task binary --skip_grid_search --mode ablation

# Reluare după întrerupere (default; CSV-urile au resume integrat)
python -m rodbn_transformer.train --dataset 1 --task binary
```

### Flag-uri principale

| Flag | Default | Rol |
|---|---|---|
| `--dataset` | — | `1`, `2` sau `3` (necesar dacă nu folosești `--all`) |
| `--task` | — | `binary` sau `multiclass` |
| `--all` | — | Rulează toate combinațiile valide secvențial |
| `--mode` | `all` | `grid_search`, `ablation` sau `all` |
| `--model_name` | `dumitrescustefan/bert-base-romanian-cased-v1` | Encoder HF. Suportat și `readerbench/RoBERT-large`. |
| `--max_length` | `512` | Lungime tokenizare |
| `--per_device_batch_size` | model-aware (`64` bert-base / `32` RoBERT-large / `32` fallback) | Batch size efectiv pe GPU (fără gradient accumulation) |
| `--num_epochs` | `5` | Epoci per fold |
| `--patience` | `2` | Early stopping pe val F1-macro |
| `--seed` | `42` | Seed pentru folds + init |
| `--output_dir` | `results` | Director rădăcină pentru output-uri |
| `--csv_path` | `mapped_dataset.csv` | Cale către dataset-ul 3 (relativ la CWD) |
| `--skip_grid_search` | — | Sare peste Grid Search |
| `--skip_ablation` | — | Sare peste Ablation |
| `--no_resume` | — | Nu sări peste rulările deja terminate |

## Output

Toate rezultatele se scriu în `results/<datasetN>_<task>/`:

| Fișier | Conținut |
|---|---|
| `grid_search.csv` | Toate combo-urile × fold-urile (append-only); coloane: `combo_id, lr, weight_decay, lora_r, fusion_dropout, fold, ...metrics` |
| `grid_search_summary.csv` | Mean ± std per combo (pentru sortare) |
| `best_config.json` | Combinația câștigătoare (max F1-macro mean) — conține `lr`, `weight_decay`, `lora_r`, `fusion_dropout` |
| `ablation.csv` | Variantele × fold-urile (append-only) |
| `ablation_summary.csv` | Mean ± std per variantă |
| `ablation_f1_chart.png` | Bar chart F1-macro per variantă |
| `REPORT.md` | Raport final (best hyperparams + tabel ablation) |
| `best_model.pt` | **Doar pentru D1 și D3** — modelul cu cel mai bun val F1-macro din varianta `full` × 5 folds. Conține `state_dict`, `model_name`, hyperparams, `label_names`, `context_scaler_*` (pentru D3). Vezi mai jos. |

## Best-model checkpoint (pentru web app)

Pentru **D1** și **D3** (cele două seturi țintă pentru deployment), pipeline-ul de ablation
salvează automat un singur fișier `results/<dsN>_<task>/best_model.pt` cu modelul cu cel mai
mare val F1-macro văzut printre cele 5 folds ale variantei `full`. Salvarea e resume-safe —
la rerulare, threshold-ul se citește din fișierul existent (un fold mai slab nu suprascrie
un model mai bun).

D2 nu produce `best_model.pt` (nu intră în web app).

### Încărcare în aplicație

```python
from rodbn_transformer.checkpoint import load_inference_model

model, tokenizer, scaler, meta = load_inference_model(
    "results/ds3_multiclass/best_model.pt",
    device="cuda",   # sau "cpu"
)

# meta["label_names"]   → ex. ["fake_news", "misinformation", "propaganda", "real_news", "satire"]
# meta["val_metrics"]   → metricile pe fold-ul câștigător
# meta["hyperparams"]   → lr, weight_decay, lora_r, fusion_dropout, pre_fusion_norm
# scaler                → StandardScaler refăcut (None pentru D1; folosit pe context features la D3)
```

Inferență (D3, cu context):

```python
import torch
enc = tokenizer(text, padding="max_length", truncation=True,
                max_length=meta["max_length"], return_tensors="pt").to(device)
ctx = torch.tensor(scaler.transform([context_features]), dtype=torch.float32, device=device)
with torch.no_grad():
    logits = model(enc["input_ids"], enc["attention_mask"], ctx)
label = meta["label_names"][int(logits.argmax(dim=1))]
```

Pentru D1 (text-only) `scaler` e `None` și se poate trimite `torch.zeros(1, 1)` ca placeholder
pentru argumentul `context` (modelul îl ignoră când `context_dim == 0`).

## Testare

```bash
# Teste unit rapide (no network, no GPU)
pytest tests/ -m "not slow and not network"

# Teste cu HF Hub (download BERT, ~440 MB)
pytest tests/ -m network

# Smoke test end-to-end (rulare reală pe D3 binary, ~5 min cu GPU)
pytest tests/test_smoke.py::test_e2e_d3_binary_minimal --run-slow
```

## Layout folder

```
rodbn_transformer/
├── __init__.py
├── data.py          # Loading D1/D2/D3, DataBundle, HFFakeNewsDataset, class weights
├── cv.py            # Stratified K-Fold indices
├── model.py         # TransformerTextBranch (LoRA), ContextBranch, RoDBNTransformer
├── trainer.py       # train_one_fold — AMP, early stopping, metrici
├── grid_search.py   # Grid Search × CV runner
├── ablation.py      # Ablation runner (full / no_context / no_lora)
├── reporter.py      # CSVAppender, summarize_*, generate_report
├── train.py         # CLI entry point: `python -m rodbn_transformer.train`
└── README.md        # Acest fișier
```

