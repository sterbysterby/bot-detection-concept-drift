# Temporal Robustness of Social Bot Detectors (MLP vs GCN)

Code for my MSc Computer Science research project (University of Lincoln, 2026).

Bot detectors are usually trained and tested on data from the same era, but bot-makers adapt over time. This project asks: **are graph-based detectors more robust to concept drift than feature-based ones?**

To compare them fairly, I built two models with **matching parameter counts (2,753) and the same nine metadata features**:

- **MLP**: a feature-based baseline that uses account metadata only
- **GCN**: a two-layer graph convolutional network that also uses the follower/friend graph

Both models are trained on older datasets (Cresci-2015, Cresci-2017) and tested on a newer one (TwiBot-22). The scaler fitted on the source data is carried forward, so the test mimics real deployment.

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

## Features

Nine metadata features are built from each account profile:

- follower, friend, status and listed counts (log-scaled)
- follower/friend ratio
- statuses per day (relative to account age)
- reputation
- screen name length and display name length

## Project structure

| File | Purpose |
|---|---|
| `models.py` | MLP (`Net`) and `GCN` model definitions |
| `utils.py` | Dataset loading, feature engineering, graph building, training and evaluation |
| `baseline.py` | MLP, in-distribution, on all three datasets |
| `gcn.py` | GCN, in-distribution (Cresci-2015, TwiBot-22) |
| `drift.py` | MLP, cross-era: trained on Cresci, tested on TwiBot-22 |
| `drift_gcn.py` | GCN, cross-era: trained on Cresci-2015, tested on TwiBot-22 |

Each script runs over 5 seeds and writes a per-seed results CSV, plus summary tables as `.csv` and LaTeX `.tex` files.

## Setup

Requires **Python 3.12+** (the code uses nested quotes inside f-strings).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Datasets

The datasets are **not included** in this repository because of their usage terms. Request or download them from their original sources:

- **Cresci-2015** and **Cresci-2017**: the [Bot Repository](https://botometer.osome.iu.edu/bot-repository/)
- **TwiBot-22**: the [TwiBot-22 GitHub page](https://github.com/LuoUndergradXJTU/TwiBot-22)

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
python baseline.py     # MLP, in-distribution
python gcn.py          # GCN, in-distribution
python drift.py        # MLP, cross-era
python drift_gcn.py    # GCN, cross-era
```

## Author

Will. MSc Computer Science, University of Lincoln.
