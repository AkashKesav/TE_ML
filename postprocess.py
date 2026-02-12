import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


class DataHandler:
    """
    A class for handling data postprocessing tasks including saving data,
    generating plots (scatter, loss curve, accuracy curve), and saving metrics.

    Attributes:
        true (array-like): Actual data values.
        pred (array-like): Predicted data values.
        name (str): Directory path for saving outputs.
        epochs_range (array-like): Range of epochs for plotting.
        loss (array-like): Loss values over epochs.
        r2 (array-like): R2 scores over epochs.
        metrics (dict): Dictionary of performance metrics.
        scatter (matplotlib.figure.Figure): Scatter plot figure.
        losscurvefig (matplotlib.figure.Figure): Loss curve figure.
        accuracycurvefig (matplotlib.figure.Figure): Accuracy curve figure.
        loss_curve_results (pd.DataFrame): Training loss results.
        loss_curve_results_valid (pd.DataFrame): Validation loss results.
    """

    def __init__(self, actual_data, predicted_data, filename, epochs_range, loss, r2, metrics):
        """
        Initialize the DataHandler.

        Args:
            actual_data (array-like): Actual data values.
            predicted_data (array-like): Predicted data values.
            filename (str): Directory path for saving outputs.
            epochs_range (array-like): Range of epochs for plotting.
            loss (array-like): Loss values over epochs.
            r2 (array-like): R2 scores over epochs.
            metrics (dict): Dictionary of performance metrics.

        Raises:
            ValueError: If data types or shapes are invalid.
        """
        try:
            self.true = np.asarray(actual_data)
            self.pred = np.asarray(predicted_data)
            if self.true.shape != self.pred.shape:
                raise ValueError("Actual and predicted data must have the same shape")
            self.name = str(filename)
            self.epochs_range = np.asarray(epochs_range) if epochs_range is not None else None
            self.loss = np.asarray(loss) if loss is not None else None
            self.r2 = np.asarray(r2) if r2 is not None else None
            self.metrics = dict(metrics) if metrics else {}
            self.scatter = None
            self.losscurvefig = None
            self.accuracycurvefig = None
            self.loss_curve_results = None
            self.loss_curve_results_valid = None
        except Exception as e:
            raise ValueError(f"Initialization error: {e}")
    
    def data_saver(self):
        """
        Save actual and predicted data to a .dat file in the specified directory.

        Creates the directory if it doesn't exist and saves data with headers.
        """
        try:
            base_name = os.path.basename(self.name)
            path = os.path.join(self.name, f"{base_name}.dat")
            os.makedirs(self.name, exist_ok=True)
            results = np.column_stack((self.true, self.pred))
            with open(path, 'w') as f:
                f.write("#true  #pred\n")
                np.savetxt(f, results, delimiter=',', fmt='%.4f')
            print(f"File '{base_name}.dat' created and data has been saved")
        except Exception as e:
            print(f"Error saving data: {e}")
    def scatterplot(self):
        """
        Generate a scatter plot of actual vs predicted values.
        """
        try:
            fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
            ax1.scatter(self.true, self.pred, alpha=0.5)
            min_val = min(np.min(self.true), np.min(self.pred))
            max_val = max(np.max(self.true), np.max(self.pred))
            ax1.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2)
            ax1.set_xlabel('Actual Values (in eV)')
            ax1.set_ylabel('Predicted Values (in eV)')
            ax1.set_title('Actual vs Predicted')
            ax1.grid(True)
            self.scatter = fig
        except Exception as e:
            print(f"Error creating scatter plot: {e}")
            self.scatter = None

    def losscurve(self, history=None):
        """
        Generate a loss curve plot from history or stored loss data.

        Args:
            history: Training history, can be list of dicts or structured array.
        """
        try:
            if history is not None:
                # Handle different history formats
                if isinstance(history, list) and history:
                    train_loss = [h.get('train_loss', 0) for h in history]
                    valid_loss = [h.get('valid_loss', None) for h in history] if 'valid_loss' in history[0] else None
                    epochs = range(1, len(history) + 1)
                elif isinstance(history, np.ndarray) and history.size > 0:
                    # Numpy array
                    train_loss = history[:, 0] if history.shape[1] > 0 else []
                    valid_loss = history[:, 1] if history.shape[1] > 1 else None
                    epochs = range(1, len(history) + 1)
                elif hasattr(history, '__len__') and len(history) > 0:
                    # Assume list of dicts or similar
                    if isinstance(history[0], dict):
                        train_loss = [h['train_loss'] for h in history]
                        valid_loss = [h.get('valid_loss', None) for h in history] if 'valid_loss' in history[0] else None
                    else:
                        train_loss = history
                        valid_loss = None
                    epochs = range(1, len(history) + 1)
                else:
                    train_loss = []
                    valid_loss = None
                    epochs = []

                fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
                ax1.plot(epochs, train_loss, label='train_loss')
                if valid_loss and any(v is not None for v in valid_loss):
                    ax1.plot(epochs, [v for v in valid_loss if v is not None], label='valid_loss')
                ax1.set_xlabel('Epochs')
                ax1.set_ylabel('Loss')
                ax1.set_title(f'Loss Curve for {self.name}')
                ax1.legend()
                ax1.grid(True)
                self.losscurvefig = fig
                self.loss_curve_results = pd.DataFrame({'epoch': epochs, 'train_loss': train_loss})
                if valid_loss:
                    self.loss_curve_results_valid = pd.DataFrame({'epoch': epochs, 'valid_loss': valid_loss})

            elif self.loss is not None and self.epochs_range is not None:
                fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
                ax1.plot(self.epochs_range, self.loss)
                ax1.set_xlabel('Epochs')
                ax1.set_ylabel('Train Loss')
                ax1.set_title('Loss Curve')
                ax1.grid(True)
                self.losscurvefig = fig
            else:
                self.losscurvefig = None
        except Exception as e:
            print(f"Error creating loss curve: {e}")
            self.losscurvefig = None


    def accuracycurve(self, history=None):
        """
        Generate an accuracy/R2 curve plot from history or stored R2 data.

        Args:
            history: Training history, can be list of dicts or structured array.
        """
        try:
            if history is not None:
                # Handle different history formats
                if isinstance(history, list) and history:
                    train_acc = [h.get('train_acc', 0) for h in history]
                    valid_acc = [h.get('valid_acc', None) for h in history] if 'valid_acc' in history[0] else None
                    epochs = range(1, len(history) + 1)
                elif isinstance(history, np.ndarray) and history.size > 0:
                    # Numpy array
                    train_acc = history[:, 0] if history.shape[1] > 0 else []
                    valid_acc = history[:, 1] if history.shape[1] > 1 else None
                    epochs = range(1, len(history) + 1)
                elif hasattr(history, '__len__') and len(history) > 0:
                    # Assume list of dicts
                    if isinstance(history[0], dict):
                        train_acc = [h.get('train_acc', 0) for h in history]
                        valid_acc = [h.get('valid_acc', None) for h in history] if 'valid_acc' in history[0] else None
                    else:
                        train_acc = history
                        valid_acc = None
                    epochs = range(1, len(history) + 1)
                else:
                    train_acc = []
                    valid_acc = None
                    epochs = []

                if train_acc:
                    fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
                    ax1.plot(epochs, train_acc, label='train_acc')
                    if valid_acc and any(v is not None for v in valid_acc):
                        ax1.plot(epochs, [v for v in valid_acc if v is not None], label='valid_acc')
                    ax1.set_xlabel('Epochs')
                    ax1.set_ylabel('Accuracy')
                    ax1.set_title(f'Accuracy Curve for {self.name}')
                    ax1.legend()
                    ax1.grid(True)
                    self.accuracycurvefig = fig
                else:
                    self.accuracycurvefig = None

            elif self.r2 is not None and self.epochs_range is not None:
                fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
                ax1.plot(self.epochs_range, self.r2)
                ax1.set_xlabel('Epochs')
                ax1.set_ylabel('R2 Score')
                ax1.set_title('Accuracy Curve')
                ax1.grid(True)
                self.accuracycurvefig = fig
            else:
                self.accuracycurvefig = None
        except Exception as e:
            print(f"Error creating accuracy curve: {e}")
            self.accuracycurvefig = None

    def save_metrics_to_file(self):
        """
        Save performance metrics to a .dat file in the specified directory.
        """
        try:
            base_name = os.path.basename(self.name)
            path = os.path.join(self.name, f"{base_name}_metrics.dat")
            os.makedirs(self.name, exist_ok=True)
            lines = [f"{key}: {value}\n" for key, value in self.metrics.items()]
            with open(path, 'w') as f:
                f.writelines(lines)
            print(f"File '{base_name}_metrics.dat' created and data has been saved")
        except Exception as e:
            print(f"Error saving metrics: {e}")
    
    def xgb_learning_curve(self, results):
        """
        Generate and save XGBoost learning curve plot.

        Args:
            results: XGBoost training results containing validation metrics.
        """
        try:
            base_name = os.path.basename(self.name)
            os.makedirs(self.name, exist_ok=True)

            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(results['validation_1']['rmse'], label='test')
            ax.set_xlabel('Boosting Rounds')
            ax.set_ylabel('RMSE')
            ax.set_title(f'XGBoost Learning Curve for {base_name}')
            ax.legend()
            ax.grid(True)
            plt.savefig(os.path.join(self.name, f'{base_name}_learning_curve.png'))
            plt.close(fig)
            print('Learning curve saved')
        except Exception as e:
            print(f"Error saving XGBoost learning curve: {e}")

    def plot_learning_curve(self, train_sizes, train_scores, test_scores):
        """
        Generate and save learning curve plot with data export.

        Args:
            train_sizes: Array of training set sizes.
            train_scores: Training scores for each size.
            test_scores: Cross-validation scores for each size.
        """
        try:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))

            train_scores_mean = np.mean(train_scores, axis=1)
            train_scores_std = np.std(train_scores, axis=1)
            test_scores_mean = np.mean(test_scores, axis=1)
            test_scores_std = np.std(test_scores, axis=1)

            ax.fill_between(train_sizes, train_scores_mean - train_scores_std,
                            train_scores_mean + train_scores_std, alpha=0.1,
                            color="r")
            ax.fill_between(train_sizes, test_scores_mean - test_scores_std,
                            test_scores_mean + test_scores_std, alpha=0.1, color="g")

            ax.plot(train_sizes, train_scores_mean, 'o-', color="r",
                    label="Training score")
            ax.plot(train_sizes, test_scores_mean, 'o-', color="g",
                    label="Cross-validation score")

            ax.set_title(f"Learning Curve for {self.name}")
            ax.set_xlabel("Training examples")
            ax.set_ylabel("Score (R2)")
            ax.legend(loc="best")
            ax.grid(True)

            base_name = os.path.basename(self.name)
            os.makedirs(self.name, exist_ok=True)

            plt.savefig(os.path.join(self.name, f'{base_name}_learning_curve.png'))
            plt.close(fig)
            print(f"Learning curve for {base_name} saved.")

            # Save data to file with header outside loop
            data_path = os.path.join(self.name, "learning_curve.dat")
            with open(data_path, "w") as f:
                f.write(f"Learning Curve for {base_name}\n")
                f.write("Train Size, Train Score, Test Score\n")
                for i, train_size in enumerate(train_sizes):
                    for fold in range(train_scores.shape[1]):
                        f.write(f"{train_size:.6f}, {train_scores[i, fold]:.6f}, {test_scores[i, fold]:.6f}\n")
        except Exception as e:
            print(f"Error creating learning curve: {e}")



    def save_all_plots(self):
        """
        Save all generated plots and associated data to files.
        """
        try:
            base_name = os.path.basename(self.name)
            os.makedirs(self.name, exist_ok=True)

            if self.scatter is not None:
                self.scatter.savefig(os.path.join(self.name, f'{base_name}_scatter_plot.png'))

            if self.losscurvefig is None:
                print('Loss curve is not made')
            else:
                self.losscurvefig.savefig(os.path.join(self.name, f'{base_name}_loss_curve.png'))
                if self.loss_curve_results is not None:
                    self.loss_curve_results.to_csv(os.path.join(self.name, f'{base_name}_loss_curve_results.csv'), index=False)
                if self.loss_curve_results_valid is not None:
                    self.loss_curve_results_valid.to_csv(os.path.join(self.name, f'{base_name}_loss_curve_results_valid.csv'), index=False)

            if self.accuracycurvefig is None:
                print('Accuracy curve is not made')
            else:
                self.accuracycurvefig.savefig(os.path.join(self.name, f'{base_name}_accuracy_curve.png'))
        except Exception as e:
            print(f"Error saving plots: {e}")
        


