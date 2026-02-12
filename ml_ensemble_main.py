import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from Models.ModelEnsembleML import ModelEnsembleML
from dataprocess import DataProcessor
from Featurizer import composition_vectorizer, Feature_Augmenter
from postprocess import DataHandler
from ensemble_config import load_config, write_default_config, set_global_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train ML ensemble with hyperparameter tuning.")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file.")
    parser.add_argument("--write-config", type=str, default=None, help="Write default config to a file and exit.")
    return parser.parse_args()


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

    # Split data
    split_cfg = cfg["split"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y,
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
    y_train_raveled = np.ravel(y_train_scaled)
    y_test_raveled = np.ravel(y_test_scaled)

    # Train ensemble
    print("Training ML ensemble...")
    model_ensemble = ModelEnsembleML(x_train=X_train, y_train=y_train_raveled, config=cfg)

    # Predictions and metrics
    print("\nGetting predictions...")
    all_predictions = model_ensemble.predict(X_test)

    print("\nEvaluating models...")
    all_metrics = model_ensemble.evaluate(X_test, y_test_raveled)

    model_names = ["voting"]
    individual_model_names = ["random_forest", "xgboost"]
    all_model_names = model_names + individual_model_names

    print("\n" + "=" * 50)
    print("ENSEMBLE MODEL RESULTS")
    print("=" * 50)
    for model_name in model_names:
        if f"{model_name}_mse" in all_metrics:
            print(
                f"{model_name.upper()} Ensemble - "
                f"MSE: {all_metrics[f'{model_name}_mse']:.4f}, "
                f"R2: {all_metrics[f'{model_name}_r2']:.4f}, "
                f"MAE: {all_metrics[f'{model_name}_mae']:.4f}, "
                f"RMSE: {all_metrics[f'{model_name}_rmse']:.4f}"
            )

    print("\n" + "=" * 50)
    print("INDIVIDUAL MODEL RESULTS")
    print("=" * 50)
    for model_name in individual_model_names:
        if f"{model_name}_mse" in all_metrics:
            print(
                f"{model_name.upper().replace('_', ' ')} - "
                f"MSE: {all_metrics[f'{model_name}_mse']:.4f}, "
                f"R2: {all_metrics[f'{model_name}_r2']:.4f}, "
                f"MAE: {all_metrics[f'{model_name}_mae']:.4f}, "
                f"RMSE: {all_metrics[f'{model_name}_rmse']:.4f}"
            )

    # Learning curves
    print("\nGenerating learning curves...")
    learning_curves = model_ensemble.get_learning_curves(X_train, y_train_raveled, cv=cfg["ml"]["cv_folds"])
    print("Learning curves generated.")

    # Results directory
    results_dir = cfg["results"]["ml_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # Save ensemble results
    for model_name in model_names:
        if model_name in all_predictions:
            pred_unscaled = y_scaler.inverse_transform(all_predictions[model_name].reshape(-1, 1))
            y_test_unscaled = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1))

            model_metrics = {
                "MSE": all_metrics[f"{model_name}_mse"],
                "R2": all_metrics[f"{model_name}_r2"],
                "MAE": all_metrics[f"{model_name}_mae"],
                "RMSE": all_metrics[f"{model_name}_rmse"]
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

            lc_key = model_name
            if model_name not in learning_curves and f"{model_name}_rf" in learning_curves:
                lc_key = f"{model_name}_rf"

            if lc_key in learning_curves:
                lc_data = learning_curves[lc_key]
                handler.plot_learning_curve(lc_data["train_sizes"], lc_data["train_scores"], lc_data["test_scores"])
                print(f"Generated learning curve plot for {lc_key}")
            else:
                print(f"No learning curve data available for {model_name}")

            print(f"Saved {model_name} ensemble results")

    # Save individual model results
    for model_name in individual_model_names:
        if model_name in all_predictions:
            pred_unscaled = y_scaler.inverse_transform(all_predictions[model_name].reshape(-1, 1))
            y_test_unscaled = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1))

            model_metrics = {
                "MSE": all_metrics[f"{model_name}_mse"],
                "R2": all_metrics[f"{model_name}_r2"],
                "MAE": all_metrics[f"{model_name}_mae"],
                "RMSE": all_metrics[f"{model_name}_rmse"]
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
            handler.save_all_plots()
            handler.save_metrics_to_file()
            handler.data_saver()

            if model_name in learning_curves:
                lc_data = learning_curves[model_name]
                handler.plot_learning_curve(lc_data["train_sizes"], lc_data["train_scores"], lc_data["test_scores"])
                print(f"Generated learning curve plot for {model_name}")
            else:
                print(f"No learning curve data available for {model_name}")

            print(f"Saved {model_name} individual model results")

    # Summary comparison plot
    plt.figure(figsize=(20, 12))
    all_display_names = (
        [name.upper() + " (Ensemble)" for name in model_names] +
        [name.upper().replace("_", " ") + " (Individual)" for name in individual_model_names]
    )

    plt.subplot(2, 2, 1)
    all_r2 = [all_metrics[f"{name}_r2"] for name in all_model_names]
    plt.bar(range(len(all_display_names)), all_r2, color=["orange", "green", "blue"])
    plt.title("R2 Score Comparison (All Models)", fontsize=14)
    plt.ylabel("R2 Score")
    plt.xticks(range(len(all_display_names)), all_display_names, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    for i, v in enumerate(all_r2):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    plt.subplot(2, 2, 2)
    all_rmse = [all_metrics[f"{name}_rmse"] for name in all_model_names]
    plt.bar(range(len(all_display_names)), all_rmse, color=["orange", "green", "blue"])
    plt.title("RMSE Comparison (All Models)", fontsize=14)
    plt.ylabel("RMSE")
    plt.xticks(range(len(all_display_names)), all_display_names, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    for i, v in enumerate(all_rmse):
        plt.text(i, v + max(all_rmse) * 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    plt.subplot(2, 2, 3)
    all_mae = [all_metrics[f"{name}_mae"] for name in all_model_names]
    plt.bar(range(len(all_display_names)), all_mae, color=["orange", "green", "blue"])
    plt.title("MAE Comparison (All Models)", fontsize=14)
    plt.ylabel("MAE")
    plt.xticks(range(len(all_display_names)), all_display_names, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    for i, v in enumerate(all_mae):
        plt.text(i, v + max(all_mae) * 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=10)

    plt.subplot(2, 2, 4)
    best_model_idx = int(np.argmax(all_r2))
    best_model_name = all_model_names[best_model_idx]
    best_pred_scaled = all_predictions[best_model_name].reshape(-1, 1)
    best_pred_unscaled = y_scaler.inverse_transform(best_pred_scaled)
    y_test_unscaled = y_scaler.inverse_transform(y_test_scaled.reshape(-1, 1))

    plt.scatter(y_test_unscaled.flatten(), best_pred_unscaled.flatten(), alpha=0.6, color="red")
    plt.plot(
        [y_test_unscaled.min(), y_test_unscaled.max()],
        [y_test_unscaled.min(), y_test_unscaled.max()],
        "k--",
        lw=2
    )
    plt.xlabel("Actual Values")
    plt.ylabel("Predicted Values")
    plt.title(f"Best Model: {all_display_names[best_model_idx]}\n(R2 = {all_r2[best_model_idx]:.4f})", fontsize=12)
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{results_dir}/model_comparison_all.png", dpi=300, bbox_inches="tight")

    print(f"\nBest performing model: {all_display_names[best_model_idx]} with R2 = {all_r2[best_model_idx]:.4f}")
    print(f"All results saved in '{results_dir}' directory")
    print(f"Model comparison plot saved as '{results_dir}/model_comparison_all.png'")

    print("\n" + "=" * 80)
    print("COMPREHENSIVE PERFORMANCE SUMMARY")
    print("=" * 80)
    print(f"{'Model':<25} {'Type':<12} {'MSE':<10} {'R2':<10} {'MAE':<10} {'RMSE':<10}")
    print("-" * 80)

    model_performance = []
    for i, model_name in enumerate(all_model_names):
        model_type = "Ensemble" if model_name in model_names else "Individual"
        model_performance.append({
            "name": all_display_names[i].replace(" (Ensemble)", "").replace(" (Individual)", ""),
            "type": model_type,
            "mse": all_metrics[f"{model_name}_mse"],
            "r2": all_metrics[f"{model_name}_r2"],
            "mae": all_metrics[f"{model_name}_mae"],
            "rmse": all_metrics[f"{model_name}_rmse"]
        })

    model_performance.sort(key=lambda x: x["r2"], reverse=True)

    for i, model in enumerate(model_performance, start=1):
        print(
            f"{i:>2}. {model['name']:<23} {model['type']:<12} "
            f"{model['mse']:<10.4f} {model['r2']:<10.4f} "
            f"{model['mae']:<10.4f} {model['rmse']:<10.4f}"
        )

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
