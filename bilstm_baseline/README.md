# Baseline BiLSTM + MLP

Modul baseline din proiectul **Fake News Detection for the Romanian Language**.
Encoder de text antrenat **from-scratch** (fără pre-training), cu vocabular construit pe corpus
și o ramură MLP pentru semnalele de context. Servește drept punct de referință pentru pipeline-ul
principal din [`../rodbn_transformer/`](../rodbn_transformer/README.md).

> Pentru contextul general al proiectului, instalare și `.env`, vezi [README-ul rădăcină](../README.md).

## Arhitectură

```
Input text (token IDs)              Input context (vector numeric)
        │                                       │
   ┌────▼────┐                            ┌─────▼─────┐
   │Embedding│                            │Linear+ReLU│
   │ (V × E) │                            │ +Dropout  │
   └────┬────┘                            │Linear+ReLU│
        │                                 │ +Dropout  │
   ┌────▼────┐                            └─────┬─────┘
   │ BiLSTM  │                                  │
   │ (E → 2H)│                            context_repr [B, M]
   └────┬────┘                                  │
   text_repr [B, 2H]                            │
        └───────────────┬─────────────────────┘
                        ▼
                  Concatenare
                ┌──────────────┐
                │ FC+ReLU+Drop │
                │ FC → logits  │
                └──────────────┘
```

- **Text:** `Embedding → BiLSTM` (2 straturi, bidirecțional). Reprezentarea documentului = ultimul `hidden state` concatenat (forward + backward).
- **Context:** MLP cu 2 straturi ascunse, ReLU + Dropout.
- **Fuziune:** concatenare → `Linear+ReLU+Dropout → Linear → logits` (2 clase: FAKE / REAL).

Definiția modelului: [`model.py`](model.py) (`DualBranchFakeNewsDetector`).
Tokenizare + vocabular + dataset-uri PyTorch: [`dataset.py`](dataset.py).

## Seturi de date suportate

| Flag | Sursă | Conține | Note |
|---|---|---|---|
| `--dataset 1` | HF `mihalca/FakeRO_updated` | Doar text | `context_dim = 0`; suportă `--task binary` și `--task multiclass` |
| `--dataset 2` | HF `upb-nlp/ro_fake_news` | Text + 15 features context | Doar `--task binary`; folosește `--no_context` pentru ablation |
| `--dataset 3` | Local CSV `mapped_dataset.csv` | Text (`body_clean`) + 15 features context | Suportă `--task binary` și `--task multiclass`; split stratificat 70/15/15 (seed `--seed`) |

### Task-uri

- `--task binary` — etichetă pozitivă `real_news` (D1/D3) sau `Știre reală` (D2); restul → FAKE.
- `--task multiclass` — taxonomia partajată cu pipeline-ul transformer:
  `fake_news`, `misinformation`, `propaganda`, `real_news`, `satire` (sortate alfabetic
  pentru indexare deterministă). **Nu e disponibil pe D2** (10 clase dezechilibrate — skip explicit, ca în transformer).

Acoperire totală: **5 combinații** (D1 binary, D1 multiclass, D2 binary, D3 binary, D3 multiclass).

## Utilizare

Rulează din **root-ul proiectului**:

```bash
# Dataset 1 — text-only (binary)
python bilstm_baseline/train.py --dataset 1 --task binary --epochs 15 --batch_size 32 --lr 1e-3

# Dataset 1 — multiclass (5 clase)
python bilstm_baseline/train.py --dataset 1 --task multiclass --epochs 15 --batch_size 32 --lr 1e-3

# Dataset 2 — text + context (binary only)
python bilstm_baseline/train.py --dataset 2 --task binary --epochs 15 --batch_size 32 --lr 1e-3

# Dataset 2 — ablation fără context
python bilstm_baseline/train.py --dataset 2 --task binary --epochs 15 --batch_size 32 --lr 1e-3 --no_context

# Dataset 3 — CSV local (binary)
python bilstm_baseline/train.py --dataset 3 --task binary --epochs 15 --batch_size 32 --lr 1e-3

# Dataset 3 — CSV local (multiclass)
python bilstm_baseline/train.py --dataset 3 --task multiclass --epochs 15 --batch_size 32 --lr 1e-3

# Toate opțiunile
python bilstm_baseline/train.py --help
```

### Flag-uri principale

| Flag | Default | Rol |
|---|---|---|
| `--dataset` | `1` | `1` (FakeRO), `2` (FaRoC) sau `3` (CSV local) |
| `--task` | `binary` | `binary` sau `multiclass` (D2 acceptă doar `binary`) |
| `--csv_path` | `<repo-root>/mapped_dataset.csv` | Calea către CSV-ul D3 (folosit doar cu `--dataset 3`) |
| `--epochs` | `15` | Număr maxim de epoci |
| `--batch_size` | `32` | Mărimea batch-ului |
| `--lr` | `1e-3` | Learning rate AdamW |
| `--weight_decay` | `1e-2` | Weight decay AdamW |
| `--patience` | `3` | Early stopping (epoci fără îmbunătățire pe val) |
| `--max_length` | `512` | Lungimea maximă a secvenței |
| `--min_freq` / `--max_vocab` | `2` / `60000` | Construcția vocabularului |
| `--embed_dim` | `128` | Dimensiunea embedding-ului (E) |
| `--lstm_hidden` | `128` | Hidden state LSTM per direcție (H) |
| `--lstm_layers` | `2` | Număr de straturi LSTM |
| `--mlp_hidden` | `64` | Hidden dim ramură context (M) |
| `--fusion_hidden` | `128` | Hidden dim cap de clasificare (F) |
| `--dropout` | `0.3` | Probabilitatea dropout |
| `--no_context` | — | Dezactivează ramura MLP (ablation pe D2 sau D3, binary sau multiclass; no-op pe D1) |
| `--save_dir` | `bilstm_baseline/checkpoints` | Director pentru checkpoint-uri |
| `--results_dir` | `bilstm_baseline/results` | Director pentru `metrics.json` (best run per combinație) |
| `--seed` | `42` | Seed random |
| `--device` | `auto` | `cpu`, `cuda` sau `auto` |

## Output

Cel mai bun model (după F1-Macro pe val) se salvează în
`bilstm_baseline/checkpoints/best_model_<run_tag>.pt`.

Metricile celei mai bune rulări se salvează în
`bilstm_baseline/results/<run_tag>/metrics.json` și conțin:

- `best_val_f1_macro` — F1-Macro pe split-ul de validare (model de referință)
- `test.accuracy`, `test.f1_macro`, `test.loss`
- `test.classification_report` (dict cu precision / recall / F1 per clasă)
- `test.confusion_matrix`
- `label_names`, `num_classes`, `no_context`, `hyperparams` (snapshot al argumentelor relevante)

`<run_tag>` e `ds<N>_<task>` pentru rulări full și `ds<N>_<task>_no_context`
pentru ablation cu `--no_context` (doar D2/D3) — așa cele două variante nu se
suprascriu reciproc.

Evaluarea finală pe test loghează aceleași metrici și în terminal.

## Rezultate

> Cifrele pot varia în funcție de seed și hardware. Valorile binary sunt cele
> deja măsurate; multiclass (D1, D3) urmează a fi populate din `results/`.

| Configurație | Accuracy | F1-Macro | # Params |
|---|---|---|---|
| D1 binary (text-only) | ~95% | ~93% | ~4.5M |
| D2 binary (text + context) | ~78% | ~77% | ~2.2M |
| D2 binary (no context, ablation) | ~62% | ~62% | ~2.2M |
| D1 multiclass (text-only) | ~93% | ~93% | ~4.5M |
| D3 multiclass (text + context) | ~41% | ~38% | ~2.4M |
| D3 multiclass (no context, ablation) | ~33% | ~32% | ~2.4M |

## Layout folder

```
bilstm_baseline/
├── dataset.py       # Vocabulary, tokenizer, FakeNewsTextDataset, FakeNewsContextDataset,
│                    # MULTICLASS_LABELS, encode_labels_binary/multiclass
├── model.py         # DualBranchFakeNewsDetector (BiLSTM + MLP fusion)
├── train.py         # CLI: parsing argumente, loaders D1/D2/D3, training loop, evaluare
├── checkpoints/     # Modele salvate per (dataset, task) (ignorat de Git)
├── results/         # metrics.json per (dataset, task) — sursa pentru tabele lucrare
└── README.md        # Acest fișier
```
