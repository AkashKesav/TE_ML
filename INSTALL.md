# Installation Guide - Hyper_parameter (Ensemble Focus)

## Quick Start

### Option A: venv (pip)

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

### Option B: Conda

```bash
conda env create -f environment.yml
conda activate hyperparameter
```

---

## Usage

```bash
# ML ensemble with Optuna tuning
python ml_ensemble_main.py

# DL ensemble with Optuna tuning
python dl_ensemble_main.py
```

---

## Configurable Runs

Both scripts support a JSON config file.

```bash
# Write a default config to edit
python ml_ensemble_main.py --write-config configs\\ensemble.json

# Run with a config
python ml_ensemble_main.py --config configs\\ensemble.json
python dl_ensemble_main.py --config configs\\ensemble.json
```

Key knobs in the config:
- Optuna study settings (resumable SQLite storage, sampler/pruner, trials)
- Search ranges for RF/XGBoost and DNN/ResNet/FFNN
- Data split, batch size, seeds, and device selection

---

## Outputs

Results are saved under:
- `ml_ensemble_results`
- `dl_ensemble_results`

These folders include plots, metrics, and Optuna study artifacts.

---

## System Requirements

- Python 3.8+
- CPU or CUDA-enabled GPU (optional)
