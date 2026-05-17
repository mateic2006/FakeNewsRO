# Fake News Detection for the Romanian Language

**Autor:** Constantin Matei
**Instituție:** Universitatea din București — Facultatea de Automatică și Calculatoare
**Tip lucrare:** Proiect de licență

---

## Despre proiect

Detectarea știrilor false în limba română printr-o arhitectură **dual-branch** care combină:

- o ramură **text** care produce o reprezentare a documentului,
- o ramură **context** (MLP) care procesează semnale numerice (lungimi, engagement, etc.),
- un cap de **fuziune + clasificare** care concatenează cele două reprezentări.

Repo-ul conține **două pipeline-uri** care împart această schemă, dar diferă prin encoder-ul de text:

| Pipeline | Folder | Encoder text | Pentru ce este |
|---|---|---|---|
| **Baseline** | [`bilstm_baseline/`](bilstm_baseline/README.md) | BiLSTM antrenat from-scratch + vocabular construit pe corpus | Baseline reproductibil, ușor, fără pre-training. Punct de referință pentru comparație. |
| **Principal (eroul lucrării)** | [`rodbn_transformer/`](rodbn_transformer/README.md) | Romanian BERT-base + adaptoare **LoRA** | Pipeline final cu 5-fold CV, Grid Search și Ablation. Rezultatele de raportare. |

Ambele pipeline-uri reutilizează ramura MLP pentru context și folosesc aceleași seturi de date.

---

## Seturi de date

| # | Sursă | Tip | Etichete utilizate |
|---|---|---|---|
| **D1** | HuggingFace `mihalca/FakeRO_updated` | Text-only | 5 clase (`real_news`, `misinformation`, `propaganda`, `satire`, `fake_news`); pentru binar: `real_news` → REAL, restul → FAKE |
| **D2** | HuggingFace `upb-nlp/ro_fake_news` | Text + 15 features context | Binar pe câmpul `supernarrative` (`Știre reală` → REAL, restul → FAKE). Multiclass nu este folosit (10 clase, dezechilibrate). |
| **D3** | `mapped_dataset.csv` (local, în root) | Text (`body_clean`) + 15 features context | Reia textul + contextul din D2, dar cu etichetele D1 mapate prin `mapped_class`. Split stratificat 70/15/15. |

Toate seturile sunt dezechilibrate; antrenarea folosește `CrossEntropyLoss(weight=...)` cu greutăți de tip
`class_weight='balanced'` (n_samples / (n_classes · n_class_i)).

---

## Instalare

```bash
# 1. Mediu virtual
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # Linux/macOS

# 2. Dependențe (acoperă ambele pipeline-uri)
pip install -r requirements.txt
```

### Token HuggingFace

Pentru a descărca dataset-urile D1 și D2 și modelul `dumitrescustefan/bert-base-romanian-cased-v1`,
creează un fișier `.env` în root:

```env
HF_TOKEN=hf_xxx
```

### Hardware

- **Baseline BiLSTM:** rulează rezonabil și pe CPU.
- **Transformer + LoRA:** recomandat GPU cu **≥ 8 GB VRAM** (rulare completă `--all` ≈ 30 h pe consumer 8 GB).

---

## Cum se rulează

### Baseline BiLSTM

```bash
python bilstm_baseline/train.py --dataset 1 --epochs 15 --batch_size 32 --lr 1e-3
python bilstm_baseline/train.py --dataset 2 --epochs 15 --batch_size 32 --lr 1e-3
```

Detalii (toate flag-urile, dataset 2 cu `--no_context` etc.) în [`bilstm_baseline/README.md`](bilstm_baseline/README.md).

### Pipeline principal (Transformer + LoRA)

```bash
# o singură combinație (Grid Search + Ablation + REPORT.md)
python -m rodbn_transformer.train --dataset 3 --task multiclass

# toate cele 5 combinații (dataset, task)
python -m rodbn_transformer.train --all
```

Detalii (acoperire experimentală, output, testare) în [`rodbn_transformer/README.md`](rodbn_transformer/README.md).

---

## Structura repo-ului

```
.
├── bilstm_baseline/        # Baseline BiLSTM + MLP (dataset.py, model.py, train.py)
├── rodbn_transformer/      # Pipeline principal: Romanian BERT + LoRA, CV, Grid Search, Ablation
├── tests/                  # Teste pentru rodbn_transformer (unit + smoke)
├── mapped_dataset.csv      # Dataset 3 (partajat de ambele pipeline-uri prin --csv_path)
├── requirements.txt        # Dependențe Python (comune)
├── .env.example            # Șablon pentru HF_TOKEN (copiază în .env)
└── README.md               # Acest fișier
```

Output-uri generate (ignorate de Git, create la rulare):
- `bilstm_baseline/checkpoints/` și `bilstm_baseline/results/` — modele + metrici pentru baseline
- `rodbn_transformer/results/<datasetN>_<task>/` — output-urile pipeline-ului transformer

---

## Citare

```bibtex
@thesis{mateic2026fakenewsro,
  title  = {Fake News Detection for the Romanian Language},
  author = {Constantin Matei},
  school = {Universitatea din București},
  year   = {2026}
}
```

## Contact

mateic2006@yahoo.com

## Licență

MIT — vezi `LICENSE`.
