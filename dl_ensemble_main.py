import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

from Models.ModelEnsembleDL import ModelEnsembleDL
from dataprocess import DataProcessor
from Featurizer import composition_vectorizer, Feature_Augmenter
from postprocess import DataHandler
from ensemble_config import load_config, write_default_config, set_global_seed, resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description="Train DL ensemble with hyperparameter tuning.")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file.")
    parser.add_argument("--write-config", type=str, default=None, help="Write default config to a file and exit.")
    return parser.parse_args()

def apply_target_transform(y, mode):
    y = np.asarray(y).reshape(-1, 1)
    if mode == "log1p":
        shift = 0.0
        min_y = float(np.min(y))
        if min_y < 0:
            shift = -min_y + 1e-6
        y_t = np.log1p(y + shift)
        return y_t, {"mode": "log1p", "shift": shift}
    return y, {"mode": "none", "shift": 0.0}


def invert_target_transform(y, info):
    y = np.asarray(y)
    if info.get("mode") == "log1p":
        shift = info.get("shift", 0.0)
        return np.expm1(y) - shift
    return y


def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mse)
    }


def main():
    args = parse_args()
    if args.write_config:
        write_default_config(args.write_config)
        print(f"Default config written to {args.write_config}")
        return

    cfg = load_config(args.config)
    set_global_seed(
        cfg["seed"],
        deterministic=cfg["torch"]["deterministic"],
        benchmark=cfg["torch"]["benchmark"]
    )

    device = resolve_device(cfg)
    print(f"Main script using device: {device}")
    if device == "cuda" and torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    print()

    # Load data
    dp = DataProcessor(cfg["data"]["csv_path"], cfg["data"]["structure_path"])
    dp.load_data()
    sample_size = cfg["data"].get("sample_size")
    if sample_size is not None:
        try:
            sample_size = int(sample_size)
        except (TypeError, ValueError):
            sample_size = None
    if sample_size and sample_size > 0:
        structs, target_df = dp.get_random_samples(sample_size)
    else:
        structs, target_df = dp.get_all_samples()

    # Featurize
    cbfv = composition_vectorizer(structs)
    cbfv_df = cbfv.get_composition_vectors()
    augmenter = Feature_Augmenter(target_df, cbfv_df)
    X, Y = augmenter.get_augmented_features()
    target_mode = cfg["dl"].get("target_transform", "none")
    Y_transformed, transform_info = apply_target_transform(Y, target_mode)

    # Split data
    split_cfg = cfg["split"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y_transformed,
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
        shuffle=split_cfg["shuffle"]
    )

    # Feature scaling
    x_scaler = StandardScaler()
    X_train = x_scaler.fit_transform(X_train)
    X_test = x_scaler.transform(X_test)

    # Target scaling
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(np.asarray(y_train).reshape(-1, 1))
    y_test_scaled = y_scaler.transform(np.asarray(y_test).reshape(-1, 1))

    print(f"X_train shape: {np.array(X_train).shape}")
    print(f"X_test shape: {np.array(X_test).shape}")

    # Initialize and train the model ensemble
    print("Training DL ensemble...")
    model_ensemble = ModelEnsembleDL(
        x_train=X_train,
        y_train=y_train_scaled,
        x_test=X_test,
        y_test=y_test_scaled,
        config=cfg,
        device=device
    )

    # Get predictions (ensemble + individual)
    print("\nGetting predictions...")
    all_predictions = model_ensemble.predict()

    # Metrics (ensemble + individual)
    print("\nEvaluating models...")
    _ = model_ensemble.evaluate(X_test, y_test_scaled)

    print("\nEvaluating individual models...")
    individual_metrics, individual_predictions = model_ensemble.evaluate_individual_models(X_test, y_test_scaled)

    print("\nGetting training histories...")
    all_histories = model_ensemble.get_histories()

    # Unscale and inverse-transform targets for postprocessing
    y_test_unscaled = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1))
    y_test_unscaled = invert_target_transform(y_test_unscaled, transform_info)

    print("\n" + "=" * 50)
    print("SAVING RESULTS AND CREATING VISUALIZATIONS")
    print("=" * 50)

    results_dir = cfg["results"]["dl_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # Compute metrics on original scale
    all_metrics = {}
    all_predictions_unscaled = {}
    for model_name, pred in all_predictions.items():
        if pred is None:
            continue
        pred_unscaled = y_scaler.inverse_transform(pred.reshape(-1, 1))
        pred_unscaled = invert_target_transform(pred_unscaled, transform_info)
        all_predictions_unscaled[model_name] = pred_unscaled
        metrics = compute_metrics(y_test_unscaled.flatten(), pred_unscaled.flatten())
        all_metrics[f"{model_name}_mse"] = metrics["MSE"]
        all_metrics[f"{model_name}_r2"] = metrics["R2"]
        all_metrics[f"{model_name}_mae"] = metrics["MAE"]
        all_metrics[f"{model_name}_rmse"] = metrics["RMSE"]

    def print_block(title, model_keys, label_map=None):
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)
        for key in model_keys:
            if f"{key}_mse" not in all_metrics:
                continue
            label = label_map.get(key, key.upper()) if label_map else key.upper()
            print(
                f"{label} - MSE: {all_metrics[f'{key}_mse']:.4f}, "
                f"R2: {all_metrics[f'{key}_r2']:.4f}, "
                f"MAE: {all_metrics[f'{key}_mae']:.4f}, "
                f"RMSE: {all_metrics[f'{key}_rmse']:.4f}"
            )

    # Print results (original scale)
    print_block(
        "INDIVIDUAL MODEL RESULTS",
        ["dnn", "resnet", "ffnn"],
        label_map={"dnn": "DNN", "resnet": "RESNET", "ffnn": "FFNN"}
    )
    print_block(
        "ENSEMBLE MODEL RESULTS",
        ["voting", "stacked", "bagging", "boosting"],
        label_map={"voting": "VOTING ENSEMBLE", "stacked": "STACKED ENSEMBLE", "bagging": "BAGGING ENSEMBLE", "boosting": "BOOSTING ENSEMBLE"}
    )

    # Save ensemble results
    ensemble_models = ["voting", "stacked", "bagging", "boosting"]
    for model_name in ensemble_models:
        if model_name in all_predictions_unscaled:
            pred_unscaled = all_predictions_unscaled[model_name]

            model_metrics = {
                "MSE": all_metrics.get(f"{model_name}_mse"),
                "R2": all_metrics.get(f"{model_name}_r2"),
                "MAE": all_metrics.get(f"{model_name}_mae"),
                "RMSE": all_metrics.get(f"{model_name}_rmse")
            }

            handler = DataHandler(
                actual_data=y_test_unscaled.flatten(),
                predicted_data=pred_unscaled.flatten(),
                filename=f"{results_dir}/{model_name}_ensemble",
                epochs_range=None,
                loss=None,
                r2=None,
                metrics=model_metrics
            )

            handler.scatterplot()
            handler.save_all_plots()
            handler.save_metrics_to_file()
            handler.data_saver()
            print(f"Saved {model_name} ensemble results")

    # Save individual model results
    for model_name in individual_predictions.keys():
        pred_unscaled = y_scaler.inverse_transform(individual_predictions[model_name].reshape(-1, 1))
        pred_unscaled = invert_target_transform(pred_unscaled, transform_info)

        model_metrics = {
            "MSE": all_metrics.get(f"{model_name}_mse"),
            "R2": all_metrics.get(f"{model_name}_r2"),
            "MAE": all_metrics.get(f"{model_name}_mae"),
            "RMSE": all_metrics.get(f"{model_name}_rmse")
        }

        handler = DataHandler(
            actual_data=y_test_unscaled.flatten(),
            predicted_data=pred_unscaled.flatten(),
            filename=f"{results_dir}/{model_name}_individual",
            epochs_range=None,
            loss=None,
            r2=None,
            metrics=model_metrics
        )

        handler.scatterplot()
        if model_name in all_histories:
            history = all_histories[model_name]
            handler.losscurve(history=history)
        handler.save_all_plots()
        handler.save_metrics_to_file()
        handler.data_saver()
        print(f"Saved {model_name} individual model results")

    # Summary comparison plot
    plt.figure(figsize=(15, 10))

    individual_model_names = ["DNN", "RESNET", "FFNN"]
    r2_scores = [all_metrics.get(f"{name.lower()}_r2", np.nan) for name in individual_model_names]

    ensemble_names = ["VOTING", "STACKED", "BAGGING", "BOOSTING"]
    ensemble_r2 = []
    for ens in ensemble_names:
        val = all_metrics.get(f"{ens.lower()}_r2", None)
        ensemble_r2.append(val if val is not None else np.nan)

    all_names = individual_model_names + ensemble_names
    all_display_names = (
        [name + " (Individual)" for name in individual_model_names] +
        [name + " (Ensemble)" for name in ensemble_names]
    )

    all_r2 = r2_scores + ensemble_r2

    plt.subplot(2, 2, 1)
    plt.bar(all_names, all_r2, color=["skyblue"] * len(individual_model_names) + ["orange"] * len(ensemble_names))
    plt.title("R2 Score Comparison")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.subplot(2, 2, 2)
    rmse_scores = [all_metrics.get(f"{name.lower()}_rmse", np.nan) for name in individual_model_names]
    ensemble_rmse = []
    for ens in ensemble_names:
        val = all_metrics.get(f"{ens.lower()}_rmse", None)
        ensemble_rmse.append(val if val is not None else np.nan)
    all_rmse = rmse_scores + ensemble_rmse
    plt.bar(all_names, all_rmse, color=["skyblue"] * len(individual_model_names) + ["orange"] * len(ensemble_names))
    plt.title("RMSE Comparison")
    plt.ylabel("RMSE")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.subplot(2, 2, 3)
    mae_scores = [all_metrics.get(f"{name.lower()}_mae", np.nan) for name in individual_model_names]
    ensemble_mae = []
    for ens in ensemble_names:
        val = all_metrics.get(f"{ens.lower()}_mae", None)
        ensemble_mae.append(val if val is not None else np.nan)
    all_mae = mae_scores + ensemble_mae
    plt.bar(all_names, all_mae, color=["skyblue"] * len(individual_model_names) + ["orange"] * len(ensemble_names))
    plt.title("MAE Comparison")
    plt.ylabel("MAE")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)

    plt.subplot(2, 2, 4)
    if len(all_r2) > 0 and all_r2[0] is not None:
        best_model_idx = int(np.nanargmax(all_r2))
        best_model_name = all_names[best_model_idx]
        try:
            if best_model_name in ["VOTING", "STACKED", "BAGGING", "BOOSTING"]:
                key = best_model_name.lower()
                if all_predictions_unscaled.get(key) is not None:
                    best_pred = all_predictions_unscaled[key].flatten()
                else:
                    best_pred = all_predictions_unscaled["voting"].flatten()
                    best_model_name = "VOTING"
            else:
                model_key = best_model_name.lower()
                if individual_predictions.get(model_key) is not None:
                    best_pred = all_predictions_unscaled[model_key].flatten()
                else:
                    available_models = [k for k, v in individual_predictions.items() if v is not None]
                    if available_models:
                        best_pred = all_predictions_unscaled[available_models[0]].flatten()
                        best_model_name = available_models[0].upper()
                    else:
                        raise ValueError("No valid predictions available")

            plt.scatter(y_test_unscaled.flatten(), best_pred, alpha=0.6, color="red")
            plt.plot(
                [y_test_unscaled.min(), y_test_unscaled.max()],
                [y_test_unscaled.min(), y_test_unscaled.max()],
                "k--",
                lw=2
            )
            plt.xlabel("Actual Values")
            plt.ylabel("Predicted Values")
            plt.title(f"Best Model: {best_model_name} (R2 = {all_r2[best_model_idx]:.4f})")
            plt.grid(alpha=0.3)
        except Exception as e:
            plt.text(0.5, 0.5, f"Error creating scatter plot: {str(e)}",
                     ha="center", va="center", transform=plt.gca().transAxes)
            plt.title("Best Model Scatter Plot (Error)")
    else:
        plt.text(0.5, 0.5, "No valid R2 scores available",
                 ha="center", va="center", transform=plt.gca().transAxes)
        plt.title("Best Model Scatter Plot (No Data)")

    plt.tight_layout()
    plt.savefig(f"{results_dir}/model_comparison.png", dpi=300, bbox_inches="tight")

    if len(all_r2) > 0 and all_r2[0] is not None:
        print(f"\nBest performing model: {best_model_name} with R2 = {all_r2[best_model_idx]:.4f}")
    else:
        print("\nNo valid model performance data available")
    print(f"All results saved in '{results_dir}' directory")
    print(f"Model comparison plot saved as '{results_dir}/model_comparison.png'")

    print("\n" + "=" * 80)
    print("COMPREHENSIVE PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"{'Model':<25} {'Type':<12} {'MSE':<10} {'R2':<10} {'MAE':<10} {'RMSE':<10}")
    print("-" * 80)

    model_performance = []
    for i, model_name in enumerate(all_names):
        model_type = "Ensemble" if model_name in ["VOTING", "STACKED", "BAGGING", "BOOSTING"] else "Individual"
        key = model_name.lower()
        mse_val = all_metrics.get(f"{key}_mse")
        r2_val = all_metrics.get(f"{key}_r2")
        mae_val = all_metrics.get(f"{key}_mae")
        rmse_val = all_metrics.get(f"{key}_rmse")

        mse_val = float(mse_val) if mse_val is not None else float("nan")
        r2_val = float(r2_val) if r2_val is not None else float("nan")
        mae_val = float(mae_val) if mae_val is not None else float("nan")
        rmse_val = float(rmse_val) if rmse_val is not None else float("nan")

        model_performance.append({
            "name": all_display_names[i].replace(" (Ensemble)", "").replace(" (Individual)", ""),
            "type": model_type,
            "mse": mse_val,
            "r2": r2_val,
            "mae": mae_val,
            "rmse": rmse_val
        })

    model_performance.sort(key=lambda x: x["r2"], reverse=True)

    for i, model in enumerate(model_performance, start=1):
        def fmt(x):
            return f"{x:.4f}" if x == x else "N/A"
        print(
            f"{i:>2}. {model['name']:<23} {model['type']:<12} "
            f"{fmt(model['mse']):<10} {fmt(model['r2']):<10} "
            f"{fmt(model['mae']):<10} {fmt(model['rmse']):<10}"
        )

    print("\n" + "=" * 80)

    if device == "cuda" and torch.cuda.is_available():
        if hasattr(model_ensemble, "dnn_net"):
            del model_ensemble.dnn_net
        if hasattr(model_ensemble, "resnet_net"):
            del model_ensemble.resnet_net
        if hasattr(model_ensemble, "ffnn_net"):
            del model_ensemble.ffnn_net
        if hasattr(model_ensemble, "boosting"):
            del model_ensemble.boosting
        if hasattr(model_ensemble, "bagging"):
            del model_ensemble.bagging
        torch.cuda.empty_cache()
        print(f"\nFinal CUDA memory allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
        print(f"CUDA memory cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
