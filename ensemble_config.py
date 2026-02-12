import json
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

DEFAULT_CONFIG = {
    "seed": 42,
    "device": "auto",
    "torch": {
        "deterministic": True,
        "benchmark": False
    },
    "data": {
        "csv_path": "mbj_bandgap.csv",
        "structure_path": "mbj_structures.pkl",
        "sample_size": None
    },
    "split": {
        "test_size": 0.2,
        "val_size": 0.2,
        "random_state": 42,
        "shuffle": True
    },
    "results": {
        "ml_dir": "ml_ensemble_results",
        "dl_dir": "dl_ensemble_results"
    },
    "optuna": {
        "ml": {
            "study_name": "ml_ensemble",
            "storage": "sqlite:///ml_ensemble_results/optuna_ml.db",
            "n_trials": 50,
            "timeout": None,
            "n_jobs": 1,
            "sampler": "tpe",
            "pruner": "median",
            "warmup_steps": 5,
            "seed": 42,
            "show_progress_bar": False
        },
        "dl": {
            "study_name": "dl_ensemble",
            "storage": "sqlite:///dl_ensemble_results/optuna_dl.db",
            "n_trials": 30,
            "timeout": None,
            "n_jobs": 1,
            "sampler": "tpe",
            "pruner": "median",
            "warmup_steps": 5,
            "seed": 42,
            "show_progress_bar": False
        }
    },
    "ml": {
        "cv_folds": 5,
        "cv_shuffle": True,
        "cv_random_state": 42,
        "n_jobs_cv": -1,
        "n_jobs_model": 1,
        "n_jobs_final": -1,
        "rf_search": {
            "n_estimators": [200, 1200],
            "max_depth": [4, 64],
            "min_samples_split": [2, 32],
            "min_samples_leaf": [1, 16],
            "max_features": ["sqrt", "log2", None],
            "bootstrap": [True, False]
        },
        "xgb_search": {
            "n_estimators": [300, 2000],
            "learning_rate": [0.01, 0.3],
            "max_depth": [3, 12],
            "subsample": [0.6, 1.0],
            "colsample_bytree": [0.6, 1.0],
            "min_child_weight": [1, 10],
            "gamma": [1e-8, 1.0],
            "reg_alpha": [1e-8, 1.0],
            "reg_lambda": [1e-8, 1.0]
        },
        "xgb_fixed": {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "device": "cpu"
        }
    },
    "dl": {
        "cv_folds": 3,
        "cv_shuffle": True,
        "valid_size": 0.2,
        "batch_size": 32,
        "verbose": 0,
        "early_stopping": {
            "patience": 10,
            "threshold": 0.0
        },
        "stacking_val_size": 0.1,
        "stacking_alpha": 1e-3,
        "target_transform": "none",
        "tuning": {
            "dnn_trials": 30,
            "resnet_trials": 30,
            "ffnn_trials": 30,
            "boosting_trials": 15,
            "bagging_trials": 15
        },
        "search": {
            "layers": [1, 5],
            "units": [32, 512],
            "dropout": [0.0, 0.5],
            "lr": [1e-5, 1e-2],
            "epochs": [10, 100],
            "activation": ["ReLU", "LeakyReLU", "ELU", "GELU"],
            "optimizer": ["Adam", "SGD", "RMSprop"],
            "criterion": ["MSELoss", "L1Loss", "SmoothL1Loss"],
            "resnet_blocks": [1, 3],
            "weight_decay": [1e-6, 1e-2],
            "batch_size": [16, 128]
        },
        "ensemble_search": {
            "n_estimators": [5, 20],
            "lr": [1e-5, 1e-2],
            "epochs": [20, 100],
            "optimizer": ["AdamW", "RMSprop"],
            "criterion": ["MSELoss", "L1Loss", "SmoothL1Loss"],
            "scheduler": ["StepLR", "ExponentialLR", "CosineAnnealingLR"],
            "step_size": [5, 20],
            "gamma_step": [0.05, 0.5],
            "gamma_exp": [0.85, 0.99],
            "t_max": [10, 100],
            "eta_min": [1e-8, 1e-4]
        },
        "enable_boosting_bagging": True
    }
}


def _deep_merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None):
    config = deepcopy(DEFAULT_CONFIG)
    if path:
        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        user_cfg = json.loads(path_obj.read_text())
        config = _deep_merge(config, user_cfg)
    return config


def write_default_config(path):
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    path_obj.write_text(json.dumps(DEFAULT_CONFIG, indent=2))


def resolve_device(config):
    device_cfg = str(config.get("device", "auto")).lower()
    if device_cfg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_cfg.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device_cfg


def set_global_seed(seed, deterministic=True, benchmark=False):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark
