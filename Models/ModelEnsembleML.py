# ModelEnsembleML - Machine Learning Ensemble Model
# Hyperparameter tuning uses Optuna with resumable studies.

import json
import os

import optuna
import numpy as np
import xgboost as xgb
from sklearn.ensemble import VotingRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import learning_curve, KFold


def _build_sampler(cfg):
    name = str(cfg.get("sampler", "tpe")).lower()
    seed = cfg.get("seed", 42)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "cmaes":
        return optuna.samplers.CmaEsSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed)


def _build_pruner(cfg):
    name = str(cfg.get("pruner", "median")).lower()
    warmup = cfg.get("warmup_steps", 5)
    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner()
    if name == "percentile":
        return optuna.pruners.PercentilePruner(25.0, n_warmup_steps=warmup)
    return optuna.pruners.MedianPruner(n_warmup_steps=warmup)


class HyparameterTuner:
    def __init__(self, x_train, y_train, config):
        self.x_train = x_train
        self.y_train = y_train
        self.config = config
        self.best_params_rf = {}
        self.best_params_xgb = {}
        self.results_dir = config["results"]["ml_dir"]

    def _get_cv(self):
        cfg = self.config["ml"]
        return KFold(
            n_splits=cfg["cv_folds"],
            shuffle=cfg["cv_shuffle"],
            random_state=cfg["cv_random_state"]
        )

    def _mean_rmse(self, y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        return float(np.sqrt(mse))

    def _sanitize_xgb_params(self, params):
        cleaned = dict(params)
        try:
            major = int(xgb.__version__.split(".")[0])
            if major < 2 and "device" in cleaned:
                cleaned.pop("device", None)
        except Exception:
            pass
        return cleaned

    def _tune_rf(self, trial):
        cfg = self.config["ml"]
        search = cfg["rf_search"]
        seed = self.config.get("seed", 42)
        n_jobs_model = cfg.get("n_jobs_model", 1)

        params = {
            "n_estimators": trial.suggest_int("n_estimators", search["n_estimators"][0], search["n_estimators"][1]),
            "max_depth": trial.suggest_int("max_depth", search["max_depth"][0], search["max_depth"][1]),
            "min_samples_split": trial.suggest_int("min_samples_split", search["min_samples_split"][0], search["min_samples_split"][1]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", search["min_samples_leaf"][0], search["min_samples_leaf"][1]),
            "max_features": trial.suggest_categorical("max_features", search["max_features"]),
            "bootstrap": trial.suggest_categorical("bootstrap", search["bootstrap"]),
            "random_state": seed,
            "n_jobs": n_jobs_model
        }

        cv = self._get_cv()
        scores = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(self.x_train)):
            X_train, X_val = self.x_train[train_idx], self.x_train[val_idx]
            y_train, y_val = self.y_train[train_idx], self.y_train[val_idx]

            model = RandomForestRegressor(**params)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = self._mean_rmse(y_val, preds)
            scores.append(rmse)
            trial.report(float(np.mean(scores)), step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    def _tune_xgb(self, trial):
        cfg = self.config["ml"]
        search = cfg["xgb_search"]
        fixed = cfg.get("xgb_fixed", {})
        seed = self.config.get("seed", 42)
        n_jobs_model = cfg.get("n_jobs_model", 1)

        params = {
            "n_estimators": trial.suggest_int("n_estimators", search["n_estimators"][0], search["n_estimators"][1]),
            "learning_rate": trial.suggest_float("learning_rate", search["learning_rate"][0], search["learning_rate"][1], log=True),
            "max_depth": trial.suggest_int("max_depth", search["max_depth"][0], search["max_depth"][1]),
            "subsample": trial.suggest_float("subsample", search["subsample"][0], search["subsample"][1]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", search["colsample_bytree"][0], search["colsample_bytree"][1]),
            "min_child_weight": trial.suggest_int("min_child_weight", search["min_child_weight"][0], search["min_child_weight"][1]),
            "gamma": trial.suggest_float("gamma", search["gamma"][0], search["gamma"][1], log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", search["reg_alpha"][0], search["reg_alpha"][1], log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", search["reg_lambda"][0], search["reg_lambda"][1], log=True),
            "random_state": seed,
            "n_jobs": n_jobs_model
        }
        params.update(fixed)
        params = self._sanitize_xgb_params(params)

        cv = self._get_cv()
        scores = []
        for fold, (train_idx, val_idx) in enumerate(cv.split(self.x_train)):
            X_train, X_val = self.x_train[train_idx], self.x_train[val_idx]
            y_train, y_val = self.y_train[train_idx], self.y_train[val_idx]

            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train)
            preds = model.predict(X_val)
            rmse = self._mean_rmse(y_val, preds)
            scores.append(rmse)
            trial.report(float(np.mean(scores)), step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    def _create_study(self, name, direction, cfg):
        sampler = _build_sampler(cfg)
        pruner = _build_pruner(cfg)
        storage = cfg.get("storage")
        if isinstance(storage, str) and storage.startswith("sqlite:///"):
            db_path = storage.replace("sqlite:///", "", 1)
            db_dir = os.path.dirname(db_path)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
        return optuna.create_study(
            study_name=name,
            direction=direction,
            sampler=sampler,
            pruner=pruner,
            storage=storage,
            load_if_exists=True
        )

    def _save_study(self, study, label):
        os.makedirs(self.results_dir, exist_ok=True)
        summary = {
            "best_value": study.best_value,
            "best_params": study.best_params
        }
        with open(os.path.join(self.results_dir, f"best_params_{label}.json"), "w") as f:
            json.dump(summary, f, indent=2)
        try:
            df = study.trials_dataframe()
            df.to_csv(os.path.join(self.results_dir, f"optuna_trials_{label}.csv"), index=False)
        except Exception:
            pass

    def tune(self):
        cfg = self.config["optuna"]["ml"]
        study_name = cfg.get("study_name", "ml_ensemble")

        study_rf = self._create_study(f"{study_name}_rf", "minimize", cfg)
        study_rf.optimize(
            self._tune_rf,
            n_trials=cfg.get("n_trials"),
            timeout=cfg.get("timeout"),
            n_jobs=cfg.get("n_jobs", 1),
            gc_after_trial=True,
            show_progress_bar=cfg.get("show_progress_bar", False)
        )
        self.best_params_rf = study_rf.best_params
        self._save_study(study_rf, "rf")

        study_xgb = self._create_study(f"{study_name}_xgb", "minimize", cfg)
        study_xgb.optimize(
            self._tune_xgb,
            n_trials=cfg.get("n_trials"),
            timeout=cfg.get("timeout"),
            n_jobs=cfg.get("n_jobs", 1),
            gc_after_trial=True,
            show_progress_bar=cfg.get("show_progress_bar", False)
        )
        self.best_params_xgb = study_xgb.best_params
        self._save_study(study_xgb, "xgb")


class ModelEnsembleML:
    def __init__(self, x_train, y_train, config):
        self.x_train = x_train
        self.y_train = y_train
        self.config = config
        self.tuner = HyparameterTuner(x_train, y_train, config)
        self.tuner.tune()
        self.models_ = {}

        cfg = self.config["ml"]
        n_jobs_final = cfg.get("n_jobs_final", -1)
        seed = self.config.get("seed", 42)
        rf_params = dict(self.tuner.best_params_rf)
        rf_params["random_state"] = seed
        xgb_params = dict(self.tuner.best_params_xgb)
        xgb_params.update(cfg.get("xgb_fixed", {}))
        xgb_params["random_state"] = seed
        xgb_params = self.tuner._sanitize_xgb_params(xgb_params)

        # Voting ensemble with RF and XGBoost
        rf = RandomForestRegressor(**rf_params, n_jobs=n_jobs_final)
        xgb_model = xgb.XGBRegressor(**xgb_params, n_jobs=n_jobs_final)
        self.voting_model = VotingRegressor(estimators=[('rf', rf), ('xgb', xgb_model)], n_jobs=n_jobs_final)
        self.voting_model.fit(self.x_train, self.y_train)
        self.models_['voting'] = self.voting_model

        # Random Forest model
        self.random_forest_model = RandomForestRegressor(**rf_params, n_jobs=n_jobs_final)
        self.random_forest_model.fit(self.x_train, self.y_train)
        self.models_['random_forest'] = self.random_forest_model

        # XGBoost model
        self.xgboost_model = xgb.XGBRegressor(**xgb_params, n_jobs=n_jobs_final)
        self.xgboost_model.fit(self.x_train, self.y_train)
        self.models_['xgboost'] = self.xgboost_model

    def predict(self, x_test):
        return {
            'voting': self.voting_model.predict(x_test),
            'random_forest': self.random_forest_model.predict(x_test),
            'xgboost': self.xgboost_model.predict(x_test)
        }

    def get_learning_curves(self, X, y, cv=5):
        all_curves = {}
        n_jobs_cv = self.config["ml"].get("n_jobs_cv", -1)

        for name, model in self.models_.items():
            try:
                if name == 'voting':
                    estimator = model.estimators_[0]
                    model_name = f"{name}_rf"
                else:
                    estimator = model
                    model_name = name

                learning_curve_result = learning_curve(
                    estimator, X, y, cv=cv, n_jobs=n_jobs_cv,
                    train_sizes=np.linspace(0.1, 1.0, 10),
                    scoring='r2'
                )
                train_sizes, train_scores, test_scores = learning_curve_result[:3]
                all_curves[model_name] = {
                    'train_sizes': train_sizes,
                    'train_scores': train_scores,
                    'test_scores': test_scores
                }
                print(f"Successfully generated learning curve for {model_name}")

            except Exception as e:
                print(f"Warning: Could not generate learning curve for {name}: {str(e)}")
                print(f"Skipping learning curve for {name}")
                continue

        return all_curves

    def evaluate(self, x_test, y_test):
        predictions = self.predict(x_test)
        metrics = {}

        for name, preds in predictions.items():
            metrics[f'{name}_mse'] = mean_squared_error(y_test, preds)
            metrics[f'{name}_r2'] = r2_score(y_test, preds)
            metrics[f'{name}_mae'] = mean_absolute_error(y_test, preds)
            metrics[f'{name}_rmse'] = np.sqrt(metrics[f'{name}_mse'])

        return metrics
