# Temporal Robustness of Social Bot Detectors (MLP vs GCN)

Code for my MSc Computer Science research project (University of Lincoln, 2026).

Bot detectors are usually trained and tested on data from the same era, but bot-makers adapt over time. This project asks: **are graph-based detectors more robust to concept drift than feature-based ones?**

To compare them fairly, I built two models with **matching parameter counts (2,753) and the same nine metadata features**:

- **MLP**: a feature-based baseline that uses account metadata only
- **GCN**: a two-layer graph convolutional network that also uses the follower/friend graph

Both models are trained on an older dataset (Cresci-2015, plus Cresci-2017 for the MLP) and tested on a newer one (TwiBot-22). The scaler fitted on the source data is carried forward, so the test mimics real deployment.

## Key results

Mean ± std over 5 seeds.

| Setting | Model | AUC | PR-AUC |
|---|---|---|---|
| In-distribution (TwiBot-22) | MLP | 0.714 ± 0.001 | 0.475 ± 0.004 |
| In-distribution (TwiBot-22) | GCN | 0.697 ± 0.001 | 0.485 ± 0.003 |
| Cross-era (Cresci-2015 → TwiBot-22) | MLP | 0.623 ± 0.007 | 0.427 ± 0.011 |
| Cross-era (Cresci-2015 → TwiBot-22) | GCN | 0.645 ± 0.002 | 0.442 ± 0.004 |

- The GCN was **~43% more resistant to concept drift**: drift-related degradation of −0.052 for the GCN vs −0.091 for the MLP.
- A three-point decomposition attributes most of the cross-era drop to **task difficulty rather than drift**: 75.5% vs 24.5% for the MLP, and 85.1% vs 14.9% for the GCN.

### How the drift decomposition works

A model trained on an old era and tested on a new one loses performance for two separate reasons: the new dataset may simply be harder, and the bots may have changed. Three ROC-AUC points separate the two:

- **Total drop** = source in-distribution AUC − cross-era AUC
- **Task difficulty** = source in-distribution AUC − target in-distribution AUC
- **Drift** = target in-distribution AUC − cross-era AUC

Each part is then given as a share of the total drop. For the MLP, for example, the total drop is 0.994 − 0.623 = 0.371, of which drift is 0.714 − 0.623 = 0.091 (24.5%).

## Limitations

- **The paradigm comparison uses one source era.** Cresci-2017 has no graph edges, so the GCN cross-era result comes from Cresci-2015 only. The MLP was tested from both.
- **The Cresci-2015 graph is sparse,** with a mean degree of about 1.6 after edges to external accounts were removed. On nodes with few neighbours the GCN behaves much like an MLP, so its robustness may come from being a more constrained model rather than from the graph itself. A denser graph would help separate the two explanations.
- **Bot prevalence differs between datasets** (about 63%, 76% and 29% bots in Cresci-2015, Cresci-2017 and TwiBot-22), which inflates PR-AUC on the Cresci datasets. ROC-AUC is therefore the primary metric.
- **Only metadata features are used.** Text features, increasingly relevant with LLM-driven bots, are left for future work.

## Features

Nine metadata features are built from each account profile:

- follower, friend, status and listed counts (log-scaled)
- follower/friend ratio
- statuses per day (relative to account age)
- reputation
- screen name length and display name length

## Training setup

| Setting | Value |
|---|---|
| Seeds | 222, 333, 444, 520, 777 (results reported as mean ± std) |
| Optimiser | Adam, learning rate 1e-3 |
| Loss | `BCEWithLogitsLoss` with `pos_weight` set from the training class balance |
| Dropout | 0.3 |
| MLP | 10 epochs; batch size 64 (Cresci) or 512 (TwiBot-22) |
| GCN | Full-batch; 200 epochs (Cresci-2015) or 80 (TwiBot-22) |
| Splits | Stratified 70/30 for the Cresci datasets; TwiBot-22's official train/test split |
| Cross-era scaling | The `StandardScaler` fitted on the source data is reused on the target |

Everything runs on CPU; no GPU is required.

## Project structure

| File | Purpose |
|---|---|
| `models.py` | MLP (`Net`) and `GCN` model definitions |
| `utils.py` | Dataset loading, feature engineering, graph building, training and evaluation |
| `mlp.py` | MLP, in-distribution, on all three datasets |
| `mlp_drift.py` | MLP, cross-era: trained on Cresci, tested on TwiBot-22 |
| `gcn.py` | GCN, in-distribution (Cresci-2015, TwiBot-22) |
| `gcn_drift.py` | GCN, cross-era: trained on Cresci-2015, tested on TwiBot-22 |

Each script runs over 5 seeds and writes a per-seed results CSV, plus summary tables as `.csv` and LaTeX `.tex` files.

## Setup

Requires **Python 3.12+** (the code uses nested quotes inside f-strings).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

The datasets are **not included** in this repository because of their usage terms. Please request them from their original authors. This project wouldn't exist without their work, so a huge thank you to:

- **Stefano Cresci and colleagues**, for the **Cresci-2015** and **Cresci-2017** datasets:
  - *Fame for sale: Efficient detection of fake Twitter followers* (Decision Support Systems, 2015)
  - *The paradigm-shift of social spambots: Evidence, theories, and tools for the arms race* (WWW Companion, 2017)
- **Shangbin Feng and the TwiBot-22 team**, for the **TwiBot-22** dataset:
  - *TwiBot-22: Towards Graph-Based Twitter Bot Detection* (NeurIPS Datasets and Benchmarks, 2022)

Place them like this:

```
Datasets/
├── Fake_project_dataset_csv/      # Cresci-2015 (TFP, E13, INT, FSF, TWT)
├── cresci-2017.csv/datasets_full.csv/
└── Twibot-22/                     # user.json, edge.csv, label.csv, split.csv
```

On the first run, TwiBot-22 users and edges are cached as `.parquet` files. Building these can take a while.

## Usage

```bash
python mlp.py          # MLP, in-distribution
python mlp_drift.py    # MLP, cross-era
python gcn.py          # GCN, in-distribution
python gcn_drift.py    # GCN, cross-era
```

## License

The code is released under the MIT License (see `LICENSE`). This covers the code in this repository only. The datasets remain under their original authors' terms.

## Author

Will. MSc Computer Science, University of Lincoln.
