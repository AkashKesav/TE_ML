# ModelEnsembleDL - Deep Learning Ensemble Model
# NOTE: Hyperparameter tuning is ENABLED for optimal performance
# Uses Optuna optimization for all models

import json
import os
import copy
import math

from skorch import NeuralNetRegressor
from skorch.callbacks import Callback, EarlyStopping, EpochScoring
try:
    from skorch.dataset import CVSplit as SkorchSplit
except Exception:
    try:
        from skorch.dataset import ValidSplit as SkorchSplit
    except Exception:
        from skorch.helper import CVSplit as SkorchSplit
try:
    from skorch.dataset import Dataset as SkorchDataset
except Exception:
    SkorchDataset = None
try:
    from skorch.helper import predefined_split as skorch_predefined_split
except Exception:
    skorch_predefined_split = None
import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from torchensemble import BaggingRegressor,GradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import numpy as np

# Default device (can be overridden by caller)
DEFAULT_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class OptunaPruningCallback(Callback):
    def __init__(self, trial, monitor="valid_r2"):
        self.trial = trial
        self.monitor = monitor

    def on_epoch_end(self, net, **kwargs):
        if len(net.history) == 0:
            return
        row = net.history[-1]
        if self.monitor not in row:
            return
        value = row[self.monitor]
        self.trial.report(float(value), step=row["epoch"])
        if self.trial.should_prune():
            raise optuna.TrialPruned()


class BestStateSaver(Callback):
    def __init__(self, monitor="valid_r2", lower_is_better=False):
        self.monitor = monitor
        self.lower_is_better = lower_is_better
        self.best_score = None
        self.best_state = None
        self._last_module_id = None

    def _is_better(self, score):
        if self.best_score is None:
            return True
        if self.lower_is_better:
            return score < self.best_score
        return score > self.best_score

    def on_train_begin(self, net, **kwargs):
        # Reset between different model fits to avoid stale state reuse
        self.best_score = None
        self.best_state = None
        self._last_module_id = id(net.module_)

    def on_epoch_end(self, net, **kwargs):
        if len(net.history) == 0:
            return
        row = net.history[-1]
        if self.monitor not in row:
            return
        score = row[self.monitor]
        if score is None or (isinstance(score, float) and math.isnan(score)):
            return
        if self._is_better(score):
            self.best_score = float(score)
            self.best_state = copy.deepcopy(net.module_.state_dict())

    def on_train_end(self, net, **kwargs):
        if self.best_state is not None:
            net.module_.load_state_dict(self.best_state)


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

class DNN(nn.Module):
    def __init__(self,inputsize,numclasses,nlayers,nunits,activationfn,dropoutsize):
        super(DNN, self).__init__()
        self.layers = nn.ModuleList()
        current_input_size = inputsize
        self.layers.append(nn.Linear(current_input_size, nunits[0]))
        self.layers.append(nn.LayerNorm(nunits[0]))
        self.layers.append(activationfn())
        self.layers.append(nn.Dropout(dropoutsize))
        current_input_size = nunits[0]
        for i in range(1, nlayers):
            self.layers.append(nn.Linear(current_input_size, nunits[i]))
            self.layers.append(nn.LayerNorm(nunits[i]))
            self.layers.append(activationfn())
            self.layers.append(nn.Dropout(dropoutsize))
            current_input_size = nunits[i]
        self.layers.append(nn.Linear(current_input_size, numclasses))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class ResNetBlock(nn.Module):   
    def __init__(self, input_size, output_size, activation_fn, dropout_size, num_blocks=1, num_classes=1):
        super(ResNetBlock, self).__init__()
        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            block = nn.Sequential(
                nn.Linear(input_size if _ == 0 else output_size, output_size),
                nn.LayerNorm(output_size),
                activation_fn(),
                nn.Dropout(dropout_size),
                nn.Linear(output_size, output_size),
                nn.LayerNorm(output_size)
            )
            self.blocks.append(block)
        self.num_blocks = num_blocks
        self.input_size = input_size
        self.output_size = output_size
        self.final_layer = nn.Linear(output_size, num_classes)
        
        # Create residual layer for size mismatch handling
        if input_size != output_size:
            self.residual_layer = nn.Linear(input_size, output_size)
        else:
            self.residual_layer = None

    def forward(self, x):
        out = x
        for i, block in enumerate(self.blocks):
            residual = out
            out = block(out)
            if i == 0 and self.residual_layer is not None:
                # If input and output sizes differ, adjust residual for the first block
                residual = self.residual_layer(residual)
            out += residual
        out = self.final_layer(out)
        return out
    
class FFNN(nn.Module):
    def __init__(self, inputsize, numclasses, nlayers, nunits, activationfn, dropoutsize):
        super(FFNN, self).__init__()
        self.layers = nn.ModuleList()
        current_input_size = inputsize
        for i in range(nlayers):
            self.layers.append(nn.Linear(current_input_size, nunits[i]))
            self.layers.append(nn.LayerNorm(nunits[i]))
            self.layers.append(activationfn())
            self.layers.append(nn.Dropout(dropoutsize))
            current_input_size = nunits[i]
        self.layers.append(nn.Linear(current_input_size, numclasses))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class HyparameterTuner:
    def __init__(self, config, device=None):
        self.config = config
        resolved = device if device is not None else DEFAULT_DEVICE
        if isinstance(resolved, str):
            resolved = torch.device(resolved)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            resolved = torch.device("cpu")
        self.device = resolved
        self.weak_dnn_net = None
        self.dnn_model = None
        self.dnn_net = None
        self.resnet_model = None
        self.resnet_net = None
        self.ffnn_model = None
        self.ffnn_net = None
        self.best_params_dnn = None
        self.best_params_resnet = None
        self.best_params_ffnn = None
        self.best_params_boosting = None
        self.best_params_bagging = None
        self.best_params_fusion = None
        self.boosting_model = None
        self.bagging_model = None
        self.fusion_model = None
        self.histories = {}
        self.results_dir = self.config["results"]["dl_dir"]

    def _build_callbacks(self, trial):
        early_cfg = self.config["dl"]["early_stopping"]
        patience = early_cfg.get("patience", 10)
        threshold = early_cfg.get("threshold", 0.0)
        best_state = BestStateSaver(monitor="valid_r2", lower_is_better=False)
        callbacks = [
            EpochScoring("r2", on_train=False, name="valid_r2", lower_is_better=False),
            EarlyStopping(monitor="valid_r2", patience=patience, threshold=threshold, lower_is_better=False),
            OptunaPruningCallback(trial, monitor="valid_r2"),
            best_state
        ]
        return callbacks

    def _build_final_callbacks(self):
        early_cfg = self.config["dl"]["early_stopping"]
        patience = early_cfg.get("patience", 10)
        threshold = early_cfg.get("threshold", 0.0)
        best_state = BestStateSaver(monitor="valid_r2", lower_is_better=False)
        return [
            EpochScoring("r2", on_train=False, name="valid_r2", lower_is_better=False),
            EarlyStopping(monitor="valid_r2", patience=patience, threshold=threshold, lower_is_better=False),
            best_state
        ]

    def _make_valid_split(self):
        valid_size = self.config["dl"]["valid_size"]
        random_state = self.config["split"]["random_state"]
        try:
            return SkorchSplit(valid_size, random_state=random_state)
        except TypeError:
            return SkorchSplit(valid_size)

    def _create_study(self, name, direction):
        opt_cfg = self.config["optuna"]["dl"]
        sampler = _build_sampler(opt_cfg)
        pruner = _build_pruner(opt_cfg)
        storage = opt_cfg.get("storage")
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

    def _to_float32(self, arr):
        return arr.astype('float32') if isinstance(arr, np.ndarray) else arr.to(dtype=torch.float32)

    def _to_numpy(self, arr):
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def _make_train_split(self, x_val, y_val):
        if skorch_predefined_split is not None and SkorchDataset is not None and x_val is not None:
            valid_ds = SkorchDataset(x_val, y_val)
            return skorch_predefined_split(valid_ds)
        return self._make_valid_split()

    def _cv_objective(self, trial, x, y, build_net):
        cv_folds = int(self.config["dl"].get("cv_folds", 1))
        if cv_folds <= 1:
            x_float32 = self._to_float32(x)
            y_float32 = self._to_float32(y)
            net = build_net(None, None)
            net.fit(x_float32, y_float32)
            preds = net.predict(self._to_numpy(x_float32))
            return float(r2_score(self._to_numpy(y_float32), preds))

        cv = KFold(
            n_splits=cv_folds,
            shuffle=self.config["dl"].get("cv_shuffle", True),
            random_state=self.config["split"]["random_state"]
        )
        scores = []
        x_arr = self._to_numpy(self._to_float32(x))
        y_arr = self._to_numpy(self._to_float32(y))

        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(x_arr)):
            x_train = x_arr[train_idx]
            y_train = y_arr[train_idx]
            x_val = x_arr[val_idx]
            y_val = y_arr[val_idx]

            net = build_net(x_val, y_val)
            net.fit(x_train, y_train)
            preds = net.predict(x_val)
            score = float(r2_score(y_val, preds))
            scores.append(score)
            trial.report(float(np.mean(scores)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    def _fallback_params_dnn(self, inputsize):
        search = self.config["dl"]["search"]
        nlayers = max(search["layers"][0], 2)
        nunits = [min(max(search["units"][0], 64), search["units"][1])] * nlayers
        return {
            "dnn_nlayers": nlayers,
            "dnn_nunits": nunits,
            "dnn_activationfn": "ReLU",
            "dnn_dropoutsize": min(max(search["dropout"][0], 0.1), search["dropout"][1]),
            "dnn_optimizer": "Adam",
            "dnn_criterion": "MSELoss",
            "epochs_dnn": max(search["epochs"][0], 30),
            "dnn_lr": min(max(search["lr"][0], 1e-4), search["lr"][1]),
            "dnn_weight_decay": min(max(search["weight_decay"][0], 1e-6), search["weight_decay"][1]),
            "dnn_batch_size": min(max(search["batch_size"][0], 32), search["batch_size"][1])
        }

    def _fallback_params_resnet(self, inputsize):
        search = self.config["dl"]["search"]
        return {
            "resnet_output_size": min(max(search["units"][0], 64), search["units"][1]),
            "resnet_activationfn": "ReLU",
            "resnet_dropoutsize": min(max(search["dropout"][0], 0.1), search["dropout"][1]),
            "resnet_num_blocks": max(search["resnet_blocks"][0], 1),
            "resnet_optimizer": "Adam",
            "resnet_criterion": "MSELoss",
            "epochs_resnet": max(search["epochs"][0], 30),
            "resnet_lr": min(max(search["lr"][0], 1e-4), search["lr"][1]),
            "resnet_weight_decay": min(max(search["weight_decay"][0], 1e-6), search["weight_decay"][1]),
            "resnet_batch_size": min(max(search["batch_size"][0], 32), search["batch_size"][1])
        }

    def _fallback_params_ffnn(self, inputsize):
        search = self.config["dl"]["search"]
        nlayers = max(search["layers"][0], 2)
        nunits = [min(max(search["units"][0], 64), search["units"][1])] * nlayers
        return {
            "ffnn_nlayers": nlayers,
            "ffnn_nunits": nunits,
            "ffnn_activationfn": "ReLU",
            "ffnn_dropoutsize": min(max(search["dropout"][0], 0.1), search["dropout"][1]),
            "ffnn_optimizer": "Adam",
            "ffnn_criterion": "MSELoss",
            "ffnn_epochs": max(search["epochs"][0], 30),
            "ffnn_lr": min(max(search["lr"][0], 1e-4), search["lr"][1]),
            "ffnn_weight_decay": min(max(search["weight_decay"][0], 1e-6), search["weight_decay"][1]),
            "ffnn_batch_size": min(max(search["batch_size"][0], 32), search["batch_size"][1])
        }

    def tune_dnn(self, trial, x, y):
        search = self.config["dl"]["search"]
        inputsize = x.shape[1]
        numclasses = 1
        nlayers = trial.suggest_int("dnn_nlayers", search["layers"][0], search["layers"][1])
        nunits = [trial.suggest_int(f"dnn_nunits_{i}", search["units"][0], search["units"][1]) for i in range(nlayers)]
        activationfn_name = trial.suggest_categorical("dnn_activationfn", search["activation"])
        activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[activationfn_name]
        dropoutsize = trial.suggest_float("dnn_dropoutsize", search["dropout"][0], search["dropout"][1])
        optimizer_name = trial.suggest_categorical("dnn_optimizer", search["optimizer"])
        optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[optimizer_name]
        criterion_name = trial.suggest_categorical("dnn_criterion", search["criterion"])
        criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[criterion_name]
        epochs_dnn = trial.suggest_int("epochs_dnn", search["epochs"][0], search["epochs"][1])
        lr = trial.suggest_float("dnn_lr", search["lr"][0], search["lr"][1], log=True)
        weight_decay = trial.suggest_float("dnn_weight_decay", search["weight_decay"][0], search["weight_decay"][1], log=True)
        batch_size = trial.suggest_int("dnn_batch_size", search["batch_size"][0], search["batch_size"][1])

        def build_net(x_val, y_val):
            dnn_model = DNN(inputsize, numclasses, nlayers, nunits, activationfn, dropoutsize)
            dnn_model.float().to(self.device)
            train_split = self._make_train_split(x_val, y_val)
            callbacks = self._build_callbacks(trial)
            return NeuralNetRegressor(
                dnn_model.float(),
                max_epochs=epochs_dnn,
                optimizer=optimizer,
                optimizer__lr=lr,
                optimizer__weight_decay=weight_decay,
                criterion=criterion,
                train_split=train_split,
                device=self.device,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=self.config["dl"].get("verbose", 0)
            )

        return self._cv_objective(trial, x, y, build_net)

    def tune_resnet(self, trial, x, y):
        search = self.config["dl"]["search"]
        inputsize = x.shape[1]
        numclasses = 1
        output_size = trial.suggest_int("resnet_output_size", search["units"][0], search["units"][1])
        activationfn_name = trial.suggest_categorical("resnet_activationfn", search["activation"])
        activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[activationfn_name]
        dropoutsize = trial.suggest_float("resnet_dropoutsize", search["dropout"][0], search["dropout"][1])
        num_blocks = trial.suggest_int("resnet_num_blocks", search["resnet_blocks"][0], search["resnet_blocks"][1])
        optimizer_name = trial.suggest_categorical("resnet_optimizer", search["optimizer"])
        optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[optimizer_name]
        criterion_name = trial.suggest_categorical("resnet_criterion", search["criterion"])
        criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[criterion_name]
        epochs_resnet = trial.suggest_int("epochs_resnet", search["epochs"][0], search["epochs"][1])
        lr = trial.suggest_float("resnet_lr", search["lr"][0], search["lr"][1], log=True)
        weight_decay = trial.suggest_float("resnet_weight_decay", search["weight_decay"][0], search["weight_decay"][1], log=True)
        batch_size = trial.suggest_int("resnet_batch_size", search["batch_size"][0], search["batch_size"][1])

        def build_net(x_val, y_val):
            resnet_model = ResNetBlock(inputsize, output_size, activationfn, dropoutsize, num_blocks, num_classes=numclasses)
            resnet_model.float().to(self.device)
            train_split = self._make_train_split(x_val, y_val)
            callbacks = self._build_callbacks(trial)
            return NeuralNetRegressor(
                resnet_model.float(),
                max_epochs=epochs_resnet,
                optimizer=optimizer,
                optimizer__lr=lr,
                optimizer__weight_decay=weight_decay,
                criterion=criterion,
                train_split=train_split,
                device=self.device,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=self.config["dl"].get("verbose", 0)
            )

        return self._cv_objective(trial, x, y, build_net)

    def tune_ffnn(self, trial, x, y):
        search = self.config["dl"]["search"]
        inputsize = x.shape[1]
        numclasses = 1
        nlayers = trial.suggest_int("ffnn_nlayers", search["layers"][0], search["layers"][1])
        nunits = [trial.suggest_int(f"ffnn_nunits_{i}", search["units"][0], search["units"][1]) for i in range(nlayers)]
        activationfn_name = trial.suggest_categorical("ffnn_activationfn", search["activation"])
        activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[activationfn_name]
        dropoutsize = trial.suggest_float("ffnn_dropoutsize", search["dropout"][0], search["dropout"][1])
        optimizer_name = trial.suggest_categorical("ffnn_optimizer", search["optimizer"])
        optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[optimizer_name]
        criterion_name = trial.suggest_categorical("ffnn_criterion", search["criterion"])
        criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[criterion_name]
        ffnn_epochs = trial.suggest_int("ffnn_epochs", search["epochs"][0], search["epochs"][1])
        lr = trial.suggest_float("ffnn_lr", search["lr"][0], search["lr"][1], log=True)
        weight_decay = trial.suggest_float("ffnn_weight_decay", search["weight_decay"][0], search["weight_decay"][1], log=True)
        batch_size = trial.suggest_int("ffnn_batch_size", search["batch_size"][0], search["batch_size"][1])

        def build_net(x_val, y_val):
            ffnn_model = FFNN(inputsize, numclasses, nlayers, nunits, activationfn, dropoutsize)
            ffnn_model.float().to(self.device)
            train_split = self._make_train_split(x_val, y_val)
            callbacks = self._build_callbacks(trial)
            return NeuralNetRegressor(
                ffnn_model.float(),
                max_epochs=ffnn_epochs,
                optimizer=optimizer,
                optimizer__lr=lr,
                optimizer__weight_decay=weight_decay,
                criterion=criterion,
                train_split=train_split,
                device=self.device,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=self.config["dl"].get("verbose", 0)
            )

        return self._cv_objective(trial, x, y, build_net)

    def tune_boosting(self, trial, train_dataloader,test_dataloader):
        if self.resnet_model is None:
            return float('inf')  # Return high loss if model not available

        ens_search = self.config["dl"]["ensemble_search"]
        n_estimators = trial.suggest_int("boosting_n_estimators", ens_search["n_estimators"][0], ens_search["n_estimators"][1])
        lr = trial.suggest_float("boosting_lr", ens_search["lr"][0], ens_search["lr"][1], log=True)
        epochs = trial.suggest_int("boosting_epochs", ens_search["epochs"][0], ens_search["epochs"][1])
        optimizer = trial.suggest_categorical("boosting_optimizer", ens_search["optimizer"])
        criterion_name = trial.suggest_categorical("boosting_criterion", ens_search["criterion"])
        criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[criterion_name]
        scheduler = trial.suggest_categorical("boosting_scheduler", ens_search["scheduler"])
        
        # Set scheduler-specific parameters
        scheduler_kwargs = {}
        if scheduler == "StepLR":
            scheduler_kwargs['step_size'] = trial.suggest_int("boosting_step_size", ens_search["step_size"][0], ens_search["step_size"][1])
            scheduler_kwargs['gamma'] = trial.suggest_float("boosting_gamma", ens_search["gamma_step"][0], ens_search["gamma_step"][1])
        elif scheduler == "ExponentialLR":
            scheduler_kwargs['gamma'] = trial.suggest_float("boosting_gamma", ens_search["gamma_exp"][0], ens_search["gamma_exp"][1])
        elif scheduler == "CosineAnnealingLR":
            scheduler_kwargs['T_max'] = trial.suggest_int("boosting_T_max", ens_search["t_max"][0], max(ens_search["t_max"][1], epochs))
            scheduler_kwargs['eta_min'] = trial.suggest_float("boosting_eta_min", ens_search["eta_min"][0], ens_search["eta_min"][1], log=True)
        
        # Ensure estimator is on the correct device
        estimator = self.resnet_model.to(self.device)
        use_cuda = self.device.type == "cuda"
        boosting = GradientBoostingRegressor(
            estimator=estimator,
            n_estimators=n_estimators,
            cuda=use_cuda
        )
        # Force device to match current environment (CPU when CUDA unavailable)
        if hasattr(boosting, 'set_device'):
            boosting.set_device(self.device)
        boosting.set_optimizer(optimizer, lr=lr)
        boosting.set_scheduler(scheduler, **scheduler_kwargs)
        boosting.criterion = criterion()
        try:
            boosting.fit(train_dataloader, epochs=epochs)
            loss = boosting.evaluate(test_dataloader)
            return float(loss)
        except Exception as e:
            print(f"Warning: Boosting trial failed: {e}")
            return float("inf")

    def tune_bagging(self, trial, train_dataloader,test_dataloader):
        if self.resnet_model is None:
            return float('inf')  # Return high loss if model not available

        ens_search = self.config["dl"]["ensemble_search"]
        n_estimators = trial.suggest_int("bagging_n_estimators", ens_search["n_estimators"][0], ens_search["n_estimators"][1])
        lr = trial.suggest_float("bagging_lr", ens_search["lr"][0], ens_search["lr"][1], log=True)
        epochs = trial.suggest_int("bagging_epochs", ens_search["epochs"][0], ens_search["epochs"][1])
        optimizer = trial.suggest_categorical("bagging_optimizer", ens_search["optimizer"])
        criterion_name = trial.suggest_categorical("bagging_criterion", ens_search["criterion"])
        criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[criterion_name]
        scheduler = trial.suggest_categorical("bagging_scheduler", ens_search["scheduler"])
        
        # Set scheduler-specific parameters
        scheduler_kwargs = {}
        if scheduler == "StepLR":
            scheduler_kwargs['step_size'] = trial.suggest_int("bagging_step_size", ens_search["step_size"][0], ens_search["step_size"][1])
            scheduler_kwargs['gamma'] = trial.suggest_float("bagging_gamma", ens_search["gamma_step"][0], ens_search["gamma_step"][1])
        elif scheduler == "ExponentialLR":
            scheduler_kwargs['gamma'] = trial.suggest_float("bagging_gamma", ens_search["gamma_exp"][0], ens_search["gamma_exp"][1])
        elif scheduler == "CosineAnnealingLR":
            scheduler_kwargs['T_max'] = trial.suggest_int("bagging_T_max", ens_search["t_max"][0], max(ens_search["t_max"][1], epochs))
            scheduler_kwargs['eta_min'] = trial.suggest_float("bagging_eta_min", ens_search["eta_min"][0], ens_search["eta_min"][1], log=True)
        
        # Ensure estimator is on the correct device
        estimator = self.resnet_model.to(self.device)
        use_cuda = self.device.type == "cuda"
        bagging = BaggingRegressor(
            estimator=estimator,
            n_estimators=n_estimators,
            cuda=use_cuda
        )
        # Force device to match current environment (CPU when CUDA unavailable)
        if hasattr(bagging, 'set_device'):
            bagging.set_device(self.device)
        bagging.set_optimizer(optimizer, lr=lr)
        bagging.set_scheduler(scheduler, **scheduler_kwargs)
        bagging.criterion = criterion()
        try:
            bagging.fit(train_dataloader, epochs=epochs)
            loss = bagging.evaluate(test_dataloader)
            return float(loss)
        except Exception as e:
            print(f"Warning: Bagging trial failed: {e}")
            return float("inf")

    def fit(self, x, y, train_dataloader=None, test_dataloader=None):
        # HYPERPARAMETER TUNING ENABLED - Using Optuna optimization
        # Optimizing all models for best performance
        
        opt_cfg = self.config["optuna"]["dl"]
        tuning_cfg = self.config["dl"]["tuning"]
        study_name = opt_cfg.get("study_name", "dl_ensemble")

        # Tune DNN
        dnn_study = self._create_study(f"{study_name}_dnn", "maximize")
        try:
            dnn_study.optimize(
                lambda trial: self.tune_dnn(trial, x, y),
                n_trials=tuning_cfg.get("dnn_trials", opt_cfg.get("n_trials")),
                timeout=opt_cfg.get("timeout"),
                n_jobs=opt_cfg.get("n_jobs", 1),
                gc_after_trial=True,
                show_progress_bar=opt_cfg.get("show_progress_bar", False)
            )
            self.best_params_dnn = dnn_study.best_params
            self._save_study(dnn_study, "dnn")
        except Exception as e:
            print(f"Warning: DNN tuning failed: {e}")
            self.best_params_dnn = self._fallback_params_dnn(x.shape[1])

        # Tune ResNet
        resnet_study = self._create_study(f"{study_name}_resnet", "maximize")
        try:
            resnet_study.optimize(
                lambda trial: self.tune_resnet(trial, x, y),
                n_trials=tuning_cfg.get("resnet_trials", opt_cfg.get("n_trials")),
                timeout=opt_cfg.get("timeout"),
                n_jobs=opt_cfg.get("n_jobs", 1),
                gc_after_trial=True,
                show_progress_bar=opt_cfg.get("show_progress_bar", False)
            )
            self.best_params_resnet = resnet_study.best_params
            self._save_study(resnet_study, "resnet")
        except Exception as e:
            print(f"Warning: ResNet tuning failed: {e}")
            self.best_params_resnet = self._fallback_params_resnet(x.shape[1])

        # Tune FFNN
        ffnn_study = self._create_study(f"{study_name}_ffnn", "maximize")
        try:
            ffnn_study.optimize(
                lambda trial: self.tune_ffnn(trial, x, y),
                n_trials=tuning_cfg.get("ffnn_trials", opt_cfg.get("n_trials")),
                timeout=opt_cfg.get("timeout"),
                n_jobs=opt_cfg.get("n_jobs", 1),
                gc_after_trial=True,
                show_progress_bar=opt_cfg.get("show_progress_bar", False)
            )
            self.best_params_ffnn = ffnn_study.best_params
            self._save_study(ffnn_study, "ffnn")
        except Exception as e:
            print(f"Warning: FFNN tuning failed: {e}")
            self.best_params_ffnn = self._fallback_params_ffnn(x.shape[1])
        
        # Use default parameters instead of hyperparameter tuning
        # self.best_params_dnn = {
        #     "dnn_nlayers": 3,
        #     "dnn_nunits_0": 128,
        #     "dnn_nunits_1": 64,
        #     "dnn_nunits_2": 32,
        #     "dnn_activationfn": "ReLU",
        #     "dnn_dropoutsize": 0.2,
        #     "dnn_optimizer": "Adam",
        #     "dnn_criterion": "MSELoss",
        #     "epochs_dnn": 50,
        #     "dnn_lr": 0.001
        # }
        
        # self.best_params_resnet = {
        #     "resnet_output_size": 128,
        #     "resnet_activationfn": "ReLU",
        #     "resnet_dropoutsize": 0.2,
        #     "resnet_num_blocks": 2,
        #     "resnet_optimizer": "Adam",
        #     "resnet_criterion": "MSELoss",
        #     "epochs_resnet": 50,
        #     "resnet_lr": 0.001
        # }
        
        # self.best_params_ffnn = {
        #     "ffnn_nlayers": 3,
        #     "ffnn_nunits_0": 128,
        #     "ffnn_nunits_1": 64,
        #     "ffnn_nunits_2": 32,
        #     "ffnn_activationfn": "ReLU",
        #     "ffnn_dropoutsize": 0.2,
        #     "ffnn_optimizer": "Adam",
        #     "ffnn_criterion": "MSELoss",
        #     "ffnn_epochs": 50,
        #     "ffnn_lr": 0.001
        # }
        
        # Train final models with best parameters
        inputsize = x.shape[1]
        numclasses = 1
        batch_size = self.config["dl"]["batch_size"]
        verbose = self.config["dl"].get("verbose", 0)
        train_split = self._make_valid_split()
        
        # DNN
        dnn_nlayers = self.best_params_dnn["dnn_nlayers"]
        dnn_nunits = [self.best_params_dnn[f"dnn_nunits_{i}"] for i in range(dnn_nlayers)]
        dnn_activationfn_name = self.best_params_dnn["dnn_activationfn"]
        dnn_activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[dnn_activationfn_name]
        dnn_dropoutsize = self.best_params_dnn["dnn_dropoutsize"]
        dnn_optimizer_name = self.best_params_dnn["dnn_optimizer"]
        dnn_optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[dnn_optimizer_name]
        dnn_criterion_name = self.best_params_dnn["dnn_criterion"]
        dnn_criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[dnn_criterion_name]
        dnn_epochs = self.best_params_dnn["epochs_dnn"]
        dnn_weight_decay = self.best_params_dnn.get("dnn_weight_decay", 0.0)
        dnn_batch_size = int(self.best_params_dnn.get("dnn_batch_size", batch_size))
        self.weak_dnn_model = DNN(inputsize, numclasses, dnn_nlayers, dnn_nunits, dnn_activationfn, dnn_dropoutsize)  # Use actual input size instead of hardcoded value
        self.weak_dnn_net = NeuralNetRegressor(
            self.weak_dnn_model.float(),
            max_epochs=10,
            optimizer=dnn_optimizer,
            optimizer__lr=self.best_params_dnn["dnn_lr"],
            optimizer__weight_decay=dnn_weight_decay,
            criterion=dnn_criterion,
            train_split=train_split,
            device=self.device,
            batch_size=dnn_batch_size,
            callbacks=self._build_final_callbacks(),
            verbose=verbose
        )
        # Ensure input data is float32 to match model dtype
        x_float32 = x.astype('float32') if isinstance(x, np.ndarray) else x.to(dtype=torch.float32)
        y_float32 = y.astype('float32') if isinstance(y, np.ndarray) else y.to(dtype=torch.float32)
        self.weak_dnn_net.fit(x_float32, y_float32)
        self.dnn_model = DNN(inputsize, numclasses, dnn_nlayers, dnn_nunits, dnn_activationfn, dnn_dropoutsize)
        self.dnn_net = NeuralNetRegressor(
            self.dnn_model.float(),
            max_epochs=dnn_epochs,
            optimizer=dnn_optimizer,
            optimizer__lr=self.best_params_dnn["dnn_lr"],
            optimizer__weight_decay=dnn_weight_decay,
            criterion=dnn_criterion,
            train_split=train_split,
            device=self.device,
            batch_size=dnn_batch_size,
            callbacks=self._build_final_callbacks(),
            verbose=verbose
        )
        self.dnn_net.fit(x_float32, y_float32)
        
        # ResNet
        resnet_output_size = self.best_params_resnet["resnet_output_size"]
        resnet_activationfn_name = self.best_params_resnet["resnet_activationfn"]
        resnet_activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[resnet_activationfn_name]
        resnet_dropoutsize = self.best_params_resnet["resnet_dropoutsize"]
        resnet_num_blocks = self.best_params_resnet["resnet_num_blocks"]
        resnet_optimizer_name = self.best_params_resnet["resnet_optimizer"]
        resnet_optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[resnet_optimizer_name]
        resnet_criterion_name = self.best_params_resnet["resnet_criterion"]
        resnet_criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[resnet_criterion_name]
        resnet_epochs = self.best_params_resnet["epochs_resnet"]
        resnet_weight_decay = self.best_params_resnet.get("resnet_weight_decay", 0.0)
        resnet_batch_size = int(self.best_params_resnet.get("resnet_batch_size", batch_size))
        self.resnet_model = ResNetBlock(inputsize, resnet_output_size, resnet_activationfn, resnet_dropoutsize, resnet_num_blocks, num_classes=numclasses)
        self.resnet_net = NeuralNetRegressor(
            self.resnet_model.float(),
            max_epochs=resnet_epochs,
            optimizer=resnet_optimizer,
            optimizer__lr=self.best_params_resnet["resnet_lr"],
            optimizer__weight_decay=resnet_weight_decay,
            criterion=resnet_criterion,
            train_split=train_split,
            device=self.device,
            batch_size=resnet_batch_size,
            callbacks=self._build_final_callbacks(),
            verbose=verbose
        )
        # Ensure input data is float32 to match model dtype
        x_float32 = x.astype('float32') if isinstance(x, np.ndarray) else x.to(dtype=torch.float32)
        y_float32 = y.astype('float32') if isinstance(y, np.ndarray) else y.to(dtype=torch.float32)
        self.resnet_net.fit(x_float32, y_float32)
        
        # FFNN
        ffnn_nlayers = self.best_params_ffnn["ffnn_nlayers"]
        ffnn_nunits = [self.best_params_ffnn[f"ffnn_nunits_{i}"] for i in range(ffnn_nlayers)]
        ffnn_activationfn_name = self.best_params_ffnn["ffnn_activationfn"]
        ffnn_activationfn = {
            "ReLU": nn.ReLU,
            "LeakyReLU": nn.LeakyReLU,
            "ELU": nn.ELU,
            "GELU": nn.GELU
        }[ffnn_activationfn_name]
        ffnn_dropoutsize = self.best_params_ffnn["ffnn_dropoutsize"]
        ffnn_optimizer_name = self.best_params_ffnn["ffnn_optimizer"]
        ffnn_optimizer = {
            "Adam": optim.Adam,
            "SGD": optim.SGD,
            "RMSprop": optim.RMSprop
        }[ffnn_optimizer_name]
        ffnn_criterion_name = self.best_params_ffnn["ffnn_criterion"]
        ffnn_criterion = {
            "MSELoss": nn.MSELoss,
            "L1Loss": nn.L1Loss,
            "SmoothL1Loss": nn.SmoothL1Loss
        }[ffnn_criterion_name]
        self.ffnn_model = FFNN(inputsize, numclasses, ffnn_nlayers, ffnn_nunits, ffnn_activationfn, ffnn_dropoutsize)
        ffnn_epochs = self.best_params_ffnn["ffnn_epochs"]
        ffnn_weight_decay = self.best_params_ffnn.get("ffnn_weight_decay", 0.0)
        ffnn_batch_size = int(self.best_params_ffnn.get("ffnn_batch_size", batch_size))
        self.ffnn_net = NeuralNetRegressor(
            self.ffnn_model.float(),
            max_epochs=ffnn_epochs,
            optimizer=ffnn_optimizer,
            optimizer__lr=self.best_params_ffnn["ffnn_lr"],
            optimizer__weight_decay=ffnn_weight_decay,
            criterion=ffnn_criterion,
            train_split=train_split,
            device=self.device,
            batch_size=ffnn_batch_size,
            callbacks=self._build_final_callbacks(),
            verbose=verbose
        )
        # Ensure input data is float32 to match model dtype
        x_float32 = x.astype('float32') if isinstance(x, np.ndarray) else x.to(dtype=torch.float32)
        y_float32 = y.astype('float32') if isinstance(y, np.ndarray) else y.to(dtype=torch.float32)
        self.ffnn_net.fit(x_float32, y_float32)
        
        # Now tune boosting and bagging after ResNet model is created
        enable_ensemble = self.config["dl"].get("enable_boosting_bagging", True)
        if enable_ensemble and train_dataloader is not None and self.resnet_model is not None:
            try:
                boosting_study = self._create_study(f"{study_name}_boosting", "minimize")
                boosting_study.optimize(
                    lambda trial: self.tune_boosting(trial, train_dataloader, test_dataloader),
                    n_trials=tuning_cfg.get("boosting_trials", opt_cfg.get("n_trials")),
                    timeout=opt_cfg.get("timeout"),
                    n_jobs=opt_cfg.get("n_jobs", 1),
                    gc_after_trial=True,
                    show_progress_bar=opt_cfg.get("show_progress_bar", False)
                )
                if np.isfinite(boosting_study.best_value):
                    self.best_params_boosting = boosting_study.best_params
                    self._save_study(boosting_study, "boosting")
                    print(f"Boosting tuning completed. Best params: {self.best_params_boosting}")
                else:
                    print("Warning: Boosting tuning produced non-finite best value; skipping.")
                    self.best_params_boosting = None
            except Exception as e:
                print(f"Warning: Boosting tuning failed: {e}")
                self.best_params_boosting = None

            try:
                bagging_study = self._create_study(f"{study_name}_bagging", "minimize")
                bagging_study.optimize(
                    lambda trial: self.tune_bagging(trial, train_dataloader, test_dataloader),
                    n_trials=tuning_cfg.get("bagging_trials", opt_cfg.get("n_trials")),
                    timeout=opt_cfg.get("timeout"),
                    n_jobs=opt_cfg.get("n_jobs", 1),
                    gc_after_trial=True,
                    show_progress_bar=opt_cfg.get("show_progress_bar", False)
                )
                if np.isfinite(bagging_study.best_value):
                    self.best_params_bagging = bagging_study.best_params
                    self._save_study(bagging_study, "bagging")
                    print(f"Bagging tuning completed. Best params: {self.best_params_bagging}")
                else:
                    print("Warning: Bagging tuning produced non-finite best value; skipping.")
                    self.best_params_bagging = None
            except Exception as e:
                print(f"Warning: Bagging tuning failed: {e}")
                self.best_params_bagging = None
        else:
            print("Warning: Skipping ensemble tuning - disabled or missing dataloader/ResNet")
            self.best_params_boosting = None
            self.best_params_bagging = None
            
            # Use default parameters for ensemble models
            # self.best_params_boosting = {
            #     "boosting_n_estimators": 10,
            #     "boosting_lr": 0.001,
            #     "boosting_epochs": 50,
            #     "boosting_optimizer": "AdamW",
            #     "boosting_criterion": "MSELoss",
            #     "boosting_scheduler": "StepLR",
            #     "boosting_step_size": 10,
            #     "boosting_gamma": 0.1
            # }
            
            # self.best_params_bagging = {
            #     "bagging_n_estimators": 10,
            #     "bagging_lr": 0.001,
            #     "bagging_epochs": 50,
            #     "bagging_optimizer": "AdamW",
            #     "bagging_criterion": "MSELoss",
            #     "bagging_scheduler": "StepLR",
            #     "bagging_step_size": 10,
            #     "bagging_gamma": 0.1
            # }
        
        if train_dataloader is not None and self.best_params_boosting is not None and self.best_params_bagging is not None:
            # Train Boosting with best parameters
            estimator = self.resnet_model.to(self.device)
            use_cuda = self.device.type == "cuda"
            self.boosting_model = GradientBoostingRegressor(
                estimator=estimator,
                n_estimators=self.best_params_boosting["boosting_n_estimators"],
                cuda=use_cuda
            )
            if hasattr(self.boosting_model, 'set_device'):
                self.boosting_model.set_device(self.device)
            optimizer = self.best_params_boosting["boosting_optimizer"]
            criterion_name = self.best_params_boosting["boosting_criterion"]
            criterion = {
                "MSELoss": nn.MSELoss,
                "L1Loss": nn.L1Loss,
                "SmoothL1Loss": nn.SmoothL1Loss
            }[criterion_name]
            self.boosting_model.set_optimizer(optimizer, lr=self.best_params_boosting["boosting_lr"])
            
            # Handle scheduler parameters based on scheduler type
            scheduler_name = self.best_params_boosting["boosting_scheduler"]
            scheduler_kwargs = {}
            
            if scheduler_name == "StepLR":
                scheduler_kwargs['step_size'] = self.best_params_boosting["boosting_step_size"]
                scheduler_kwargs['gamma'] = self.best_params_boosting["boosting_gamma"]
            elif scheduler_name == "ExponentialLR":
                scheduler_kwargs['gamma'] = self.best_params_boosting["boosting_gamma"]
            elif scheduler_name == "CosineAnnealingLR":
                scheduler_kwargs['T_max'] = self.best_params_boosting["boosting_T_max"]
                scheduler_kwargs['eta_min'] = self.best_params_boosting["boosting_eta_min"]
            
            self.boosting_model.set_scheduler(scheduler_name, **scheduler_kwargs)
            self.boosting_model.criterion = criterion()
            self.boosting_model.fit(train_dataloader, epochs=self.best_params_boosting["boosting_epochs"])
            
            # Train Bagging with best parameters
            estimator = self.resnet_model.to(self.device)
            use_cuda = self.device.type == "cuda"
            self.bagging_model = BaggingRegressor(
                estimator=estimator,
                n_estimators=self.best_params_bagging["bagging_n_estimators"],
                cuda=use_cuda
            )
            if hasattr(self.bagging_model, 'set_device'):
                self.bagging_model.set_device(self.device)
            optimizer = self.best_params_bagging["bagging_optimizer"]
            criterion_name = self.best_params_bagging["bagging_criterion"]
            criterion = {
                "MSELoss": nn.MSELoss,
                "L1Loss": nn.L1Loss,
                "SmoothL1Loss": nn.SmoothL1Loss
            }[criterion_name]
            self.bagging_model.set_optimizer(optimizer, lr=self.best_params_bagging["bagging_lr"])
            
            # Handle scheduler parameters based on scheduler type
            scheduler_name = self.best_params_bagging["bagging_scheduler"]
            scheduler_kwargs = {}
            
            if scheduler_name == "StepLR":
                scheduler_kwargs['step_size'] = self.best_params_bagging["bagging_step_size"]
                scheduler_kwargs['gamma'] = self.best_params_bagging["bagging_gamma"]
            elif scheduler_name == "ExponentialLR":
                scheduler_kwargs['gamma'] = self.best_params_bagging["bagging_gamma"]
            elif scheduler_name == "CosineAnnealingLR":
                scheduler_kwargs['T_max'] = self.best_params_bagging["bagging_T_max"]
                scheduler_kwargs['eta_min'] = self.best_params_bagging["bagging_eta_min"]
            
            self.bagging_model.set_scheduler(scheduler_name, **scheduler_kwargs)
            self.bagging_model.criterion = criterion()
            self.bagging_model.fit(train_dataloader, epochs=self.best_params_bagging["bagging_epochs"])
            print("Ensemble training completed: Boosting and Bagging trained.")
            
        
        self.histories['dnn'] = self.dnn_net.history_
        self.histories['resnet'] = self.resnet_net.history_
        self.histories['ffnn'] = self.ffnn_net.history_
        os.makedirs(self.results_dir, exist_ok=True)
        with open(os.path.join(self.results_dir, "best_params_boosting.json"), "w") as f:
            json.dump(self.best_params_boosting, f, indent=2)
        with open(os.path.join(self.results_dir, "best_params_bagging.json"), "w") as f:
            json.dump(self.best_params_bagging, f, indent=2)
        with open(os.path.join(self.results_dir, "best_params_ffnn.json"), "w") as f:
            json.dump(self.best_params_ffnn, f, indent=2)
        with open(os.path.join(self.results_dir, "best_params_resnet.json"), "w") as f:
            json.dump(self.best_params_resnet, f, indent=2)
        with open(os.path.join(self.results_dir, "best_params_dnn.json"), "w") as f:
            json.dump(self.best_params_dnn, f, indent=2)
        
        return self.dnn_net, self.resnet_net, self.ffnn_net, self.weak_dnn_net, self.resnet_model, self.ffnn_model, self.weak_dnn_model, self.dnn_model, self.boosting_model, self.bagging_model, self.histories

class ModelEnsembleDL:
    def __init__(self, x_train, y_train, x_test, y_test, config, device=None):
        if device is None:
            resolved = DEFAULT_DEVICE
        elif isinstance(device, torch.device):
            resolved = device
        else:
            resolved = torch.device(device)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            resolved = torch.device("cpu")
        self.device = resolved
        self.config = config
        self.x_train = x_train
        self.y_train = y_train
        self.x_test = x_test
        self.y_test = y_test
        self.results_dir = self.config["results"]["dl_dir"]
        self.hypertuner = HyparameterTuner(config, device=self.device)
        self.weighted_weights_ = None
        self.weighted_bias_ = 0.0
        self.x_stack = None
        self.y_stack = None

        stack_val_size = float(self.config["dl"].get("stacking_val_size", 0.0))
        if stack_val_size > 0:
            self.x_train_fit, self.x_stack, self.y_train_fit, self.y_stack = train_test_split(
                self.x_train,
                self.y_train,
                test_size=stack_val_size,
                random_state=self.config["split"]["random_state"],
                shuffle=True
            )
        else:
            self.x_train_fit = self.x_train
            self.y_train_fit = self.y_train
        
        # Create DataLoaders with pinned memory for faster GPU transfers
        batch_size = self.config["dl"]["batch_size"]
        self.train_dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(self.x_train_fit, dtype=torch.float32), 
                torch.tensor(self.y_train_fit, dtype=torch.float32)
            ),
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True if self.device.type == 'cuda' else False,
            num_workers=0  # Keep 0 for CUDA compatibility
        )
        self.test_dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(x_test, dtype=torch.float32), 
                torch.tensor(y_test, dtype=torch.float32)
            ),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True if self.device.type == 'cuda' else False,
            num_workers=0  # Keep 0 for CUDA compatibility
        )
        self.dnn_net, self.resnet_net, self.ffnn_net, self.weak_dnn_net, self.resnet_model, self.ffnn_model, self.weak_dnn_model, self.dnn_model, self.boosting, self.bagging, self.histories = self.hypertuner.fit(
            self.x_train_fit,
            self.y_train_fit,
            self.train_dataloader,
            self.test_dataloader
        )
        self._fit_weighted_ensemble()
        
    def get_histories(self):
        return self.histories

    def _fit_weighted_ensemble(self):
        if self.x_stack is None or self.y_stack is None:
            self.weighted_weights_ = np.array([1.0 / 3.0] * 3, dtype=float)
            self.weighted_bias_ = 0.0
            return

        preds = self.get_individual_predictions(self.x_stack)
        dnn_pred = preds["dnn"].reshape(-1)
        resnet_pred = preds["resnet"].reshape(-1)
        ffnn_pred = preds["ffnn"].reshape(-1)
        X_meta = np.vstack([dnn_pred, resnet_pred, ffnn_pred]).T
        y_meta = self._to_numpy(self.y_stack).reshape(-1)

        alpha = float(self.config["dl"].get("stacking_alpha", 1e-3))
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(X_meta, y_meta)
        self.weighted_weights_ = ridge.coef_
        self.weighted_bias_ = ridge.intercept_

    def _to_numpy(self, arr):
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)
        
    def predict(self):
        # Ensure input data is float32 to match model dtype
        x_test_float32 = self.x_test.astype('float32') if isinstance(self.x_test, np.ndarray) else self.x_test.to(dtype=torch.float32)
        
        # Ensure all models are on the correct device
        # Skorch models should already be configured with device, but double-check
        if hasattr(self.dnn_net, 'module_'):
            self.dnn_net.module_.to(self.device)
        if hasattr(self.resnet_net, 'module_'):
            self.resnet_net.module_.to(self.device)
        if hasattr(self.ffnn_net, 'module_'):
            self.ffnn_net.module_.to(self.device)
        
        # Move ensemble models to the correct device (if they exist)
        if self.bagging is not None:
            self.bagging.to(self.device)
        if self.boosting is not None:
            self.boosting.to(self.device)
        
        # For skorch models, input should be numpy array, not tensor
        if isinstance(x_test_float32, torch.Tensor):
            x_test_numpy = x_test_float32.cpu().numpy()
        else:
            x_test_numpy = x_test_float32
        
        # Get predictions from individual models using numpy arrays
        dnn_pred = self.dnn_net.predict(x_test_numpy)
        resnet_pred = self.resnet_net.predict(x_test_numpy)
        ffnn_pred = self.ffnn_net.predict(x_test_numpy)
        
        # Average predictions for custom voting
        voting_pred = (dnn_pred + resnet_pred + ffnn_pred) / 3.0
        stacked_pred = None
        if self.weighted_weights_ is not None and len(self.weighted_weights_) == 3:
            stacked_pred = (
                dnn_pred * self.weighted_weights_[0]
                + resnet_pred * self.weighted_weights_[1]
                + ffnn_pred * self.weighted_weights_[2]
                + self.weighted_bias_
            )
        else:
            stacked_pred = voting_pred
        
        # For ensemble models, convert numpy input to tensor on correct device
        if isinstance(x_test_float32, torch.Tensor):
            x_test_tensor = x_test_float32.to(self.device)
        else:
            x_test_tensor = torch.tensor(x_test_float32, dtype=torch.float32, device=self.device)
        
        # Get ensemble predictions if models exist
        bagging_pred = self.bagging.predict(x_test_tensor) if self.bagging is not None else None
        boosting_pred = self.boosting.predict(x_test_tensor) if self.boosting is not None else None
        
        # Return all predictions including individual models
        predictions = {
            'dnn': dnn_pred,
            'resnet': resnet_pred,
            'ffnn': ffnn_pred,
            'voting': voting_pred,
            'stacked': stacked_pred,
            'bagging': bagging_pred.cpu().numpy() if bagging_pred is not None else None,
            'boosting': boosting_pred.cpu().numpy() if boosting_pred is not None else None
        }
        
        return predictions
    
    def evaluate(self, x_test, y_test):
        # Ensure input data is float32 to match model dtype
        x_test_float32 = x_test.astype('float32') if isinstance(x_test, np.ndarray) else x_test.to(dtype=torch.float32)
        y_test_float32 = y_test.astype('float32') if isinstance(y_test, np.ndarray) else y_test.to(dtype=torch.float32)
        
        # Ensure all models are on the correct device
        if hasattr(self.dnn_net, 'module_'):
            self.dnn_net.module_.to(self.device)
        if hasattr(self.resnet_net, 'module_'):
            self.resnet_net.module_.to(self.device)
        if hasattr(self.ffnn_net, 'module_'):
            self.ffnn_net.module_.to(self.device)
        
        # For skorch models, input should be numpy array, not tensor
        if isinstance(x_test_float32, torch.Tensor):
            x_test_numpy = x_test_float32.cpu().numpy()
        else:
            x_test_numpy = x_test_float32
        
        # Get predictions from individual models for custom voting using numpy arrays
        y_pred_dnn = self.dnn_net.predict(x_test_numpy)
        y_pred_resnet = self.resnet_net.predict(x_test_numpy)
        y_pred_ffnn = self.ffnn_net.predict(x_test_numpy)
        # Average predictions for voting regressor
        y_pred_voting = (y_pred_dnn + y_pred_resnet + y_pred_ffnn) / 3.0
        if self.weighted_weights_ is not None and len(self.weighted_weights_) == 3:
            y_pred_stacked = (
                y_pred_dnn * self.weighted_weights_[0]
                + y_pred_resnet * self.weighted_weights_[1]
                + y_pred_ffnn * self.weighted_weights_[2]
                + self.weighted_bias_
            )
        else:
            y_pred_stacked = y_pred_voting
        
        # Initialize metrics dictionary with individual model metrics
        metrics = {
            'dnn_mse': 0,
            'dnn_r2': 0,
            'dnn_mae': 0,
            'dnn_rmse': 0,
            'resnet_mse': 0,
            'resnet_r2': 0,
            'resnet_mae': 0,
            'resnet_rmse': 0,
            'ffnn_mse': 0,
            'ffnn_r2': 0,
            'ffnn_mae': 0,
            'ffnn_rmse': 0,
            'voting_mse': 0,
            'voting_r2': 0,
            'voting_mae': 0,
            'voting_rmse': 0,
            'stacked_mse': 0,
            'stacked_r2': 0,
            'stacked_mae': 0,
            'stacked_rmse': 0,
            'bagging_mse': None,
            'bagging_r2': None,
            'bagging_mae': None,
            'bagging_rmse': None,
            'boosting_mse': None,
            'boosting_r2': None,
            'boosting_mae': None,
            'boosting_rmse': None
        }
        
        # Calculate individual model metrics
        # DNN metrics
        y_true = self._to_numpy(y_test_float32)
        dnn_mse = mean_squared_error(y_true, y_pred_dnn)
        dnn_r2 = r2_score(y_true, y_pred_dnn)
        dnn_mae = mean_absolute_error(y_true, y_pred_dnn)
        dnn_rmse = np.sqrt(dnn_mse)
        
        metrics['dnn_mse'] = dnn_mse
        metrics['dnn_r2'] = dnn_r2
        metrics['dnn_mae'] = dnn_mae
        metrics['dnn_rmse'] = dnn_rmse
        
        # ResNet metrics
        resnet_mse = mean_squared_error(y_true, y_pred_resnet)
        resnet_r2 = r2_score(y_true, y_pred_resnet)
        resnet_mae = mean_absolute_error(y_true, y_pred_resnet)
        resnet_rmse = np.sqrt(resnet_mse)
        
        metrics['resnet_mse'] = resnet_mse
        metrics['resnet_r2'] = resnet_r2
        metrics['resnet_mae'] = resnet_mae
        metrics['resnet_rmse'] = resnet_rmse
        
        # FFNN metrics
        ffnn_mse = mean_squared_error(y_true, y_pred_ffnn)
        ffnn_r2 = r2_score(y_true, y_pred_ffnn)
        ffnn_mae = mean_absolute_error(y_true, y_pred_ffnn)
        ffnn_rmse = np.sqrt(ffnn_mse)
        
        metrics['ffnn_mse'] = ffnn_mse
        metrics['ffnn_r2'] = ffnn_r2
        metrics['ffnn_mae'] = ffnn_mae
        metrics['ffnn_rmse'] = ffnn_rmse
        
        # Calculate voting metrics
        voting_mse = mean_squared_error(y_true, y_pred_voting)
        voting_r2 = r2_score(y_true, y_pred_voting)
        voting_mae = mean_absolute_error(y_true, y_pred_voting)
        voting_rmse = np.sqrt(voting_mse)
        
        metrics['voting_mse'] = voting_mse
        metrics['voting_r2'] = voting_r2
        metrics['voting_mae'] = voting_mae
        metrics['voting_rmse'] = voting_rmse

        stacked_mse = mean_squared_error(y_true, y_pred_stacked)
        stacked_r2 = r2_score(y_true, y_pred_stacked)
        stacked_mae = mean_absolute_error(y_true, y_pred_stacked)
        stacked_rmse = np.sqrt(stacked_mse)

        metrics['stacked_mse'] = stacked_mse
        metrics['stacked_r2'] = stacked_r2
        metrics['stacked_mae'] = stacked_mae
        metrics['stacked_rmse'] = stacked_rmse
        
        # Calculate bagging metrics if model exists
        y_pred_bagging = None
        if self.bagging is not None:
            # For ensemble models, convert numpy input to tensor on correct device
            if isinstance(x_test_float32, torch.Tensor):
                x_test_tensor = x_test_float32.to(self.device)
            else:
                x_test_tensor = torch.tensor(x_test_float32, dtype=torch.float32, device=self.device)
            
            y_pred_bagging_tensor = self.bagging.predict(x_test_tensor)
            y_pred_bagging = y_pred_bagging_tensor.cpu().numpy()
            
            bagging_mse = mean_squared_error(y_true, y_pred_bagging)
            bagging_r2 = r2_score(y_true, y_pred_bagging)
            bagging_mae = mean_absolute_error(y_true, y_pred_bagging)
            bagging_rmse = np.sqrt(bagging_mse)
            
            metrics['bagging_mse'] = bagging_mse
            metrics['bagging_r2'] = bagging_r2
            metrics['bagging_mae'] = bagging_mae
            metrics['bagging_rmse'] = bagging_rmse
        
        # Calculate boosting metrics if model exists
        y_pred_boosting = None
        if self.boosting is not None:
            # For ensemble models, convert numpy input to tensor on correct device
            if isinstance(x_test_float32, torch.Tensor):
                x_test_tensor = x_test_float32.to(self.device)
            else:
                x_test_tensor = torch.tensor(x_test_float32, dtype=torch.float32, device=self.device)
            
            y_pred_boosting_tensor = self.boosting.predict(x_test_tensor)
            y_pred_boosting = y_pred_boosting_tensor.cpu().numpy()
            
            boosting_mse = mean_squared_error(y_true, y_pred_boosting)
            boosting_r2 = r2_score(y_true, y_pred_boosting)
            boosting_mae = mean_absolute_error(y_true, y_pred_boosting)
            boosting_rmse = np.sqrt(boosting_mse)
            
            metrics['boosting_mse'] = boosting_mse
            metrics['boosting_r2'] = boosting_r2
            metrics['boosting_mae'] = boosting_mae
            metrics['boosting_rmse'] = boosting_rmse

        print(f"y_test shape: {y_test.shape}")
        print(f"y_pred_voting shape: {y_pred_voting.shape}")
        if y_pred_bagging is not None:
            print(f"y_pred_bagging shape: {y_pred_bagging.shape}")
        if y_pred_boosting is not None:
            print(f"y_pred_boosting shape: {y_pred_boosting.shape}")

        return metrics

    def get_individual_predictions(self, x_test):
        """Get predictions from individual models separately"""
        # Ensure input data is float32 to match model dtype
        x_test_float32 = x_test.astype('float32') if isinstance(x_test, np.ndarray) else x_test.to(dtype=torch.float32)
        
        # Ensure all models are on the correct device
        if hasattr(self.dnn_net, 'module_'):
            self.dnn_net.module_.to(self.device)
        if hasattr(self.resnet_net, 'module_'):
            self.resnet_net.module_.to(self.device)
        if hasattr(self.ffnn_net, 'module_'):
            self.ffnn_net.module_.to(self.device)
        
        # For skorch models, input should be numpy array, not tensor
        if isinstance(x_test_float32, torch.Tensor):
            x_test_numpy = x_test_float32.cpu().numpy()
        else:
            x_test_numpy = x_test_float32
        
        # Get predictions from individual models using numpy arrays
        dnn_pred = self.dnn_net.predict(x_test_numpy)
        resnet_pred = self.resnet_net.predict(x_test_numpy)
        ffnn_pred = self.ffnn_net.predict(x_test_numpy)
        
        return {
            'dnn': dnn_pred,
            'resnet': resnet_pred,
            'ffnn': ffnn_pred
        }
    
    def evaluate_individual_models(self, x_test, y_test):
        """Evaluate individual models separately"""
        predictions = self.get_individual_predictions(x_test)
        
        # Ensure y_test is float32
        y_test_float32 = y_test.astype('float32') if isinstance(y_test, np.ndarray) else y_test.to(dtype=torch.float32)
        y_true = self._to_numpy(y_test_float32)
        
        individual_metrics = {}
        
        for model_name, pred in predictions.items():
            mse = mean_squared_error(y_true, pred)
            r2 = r2_score(y_true, pred)
            mae = mean_absolute_error(y_true, pred)
            rmse = np.sqrt(mse)
            
            individual_metrics[model_name] = {
                'mse': mse,
                'r2': r2,
                'mae': mae,
                'rmse': rmse
            }
        
        return individual_metrics, predictions
