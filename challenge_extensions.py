import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance

# ==========================================
# TIER 1: THRESHOLD OPTIMIZATION
# ==========================================

def optimize_threshold(model, X_test, y_test, output_path="results/threshold_sweep.png"):
    """
    Sweeps classification thresholds from 0.1 to 0.9 to find the optimal 
    operating point based on business constraints.
    """
    thresholds = np.arange(0.1, 0.95, 0.05)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    sweep_results = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        
        # Calculate metrics for the current threshold
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Estimate number of alerts per 1000 customers
        alerts_per_1000 = (y_pred.sum() / len(y_test)) * 1000
        
        sweep_results.append({
            'threshold': round(t, 2),
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'expected_alerts': alerts_per_1000
        })
    
    df_results = pd.DataFrame(sweep_results)
    
    # Visualization of the trade-off
    plt.figure(figsize=(10, 6))
    plt.plot(df_results['threshold'], df_results['precision'], marker='o', label='Precision')
    plt.plot(df_results['threshold'], df_results['recall'], marker='o', label='Recall')
    plt.plot(df_results['threshold'], df_results['f1'], '--', label='F1-Score')
    
    # Business Constraint: Petra Telecom retention team capacity (150 alerts per month)
    plt.axhline(y=0.15, color='red', linestyle=':', label='Capacity Constraint (15% limit)')
    
    plt.title("Threshold Optimization Sweep")
    plt.xlabel("Classification Threshold")
    plt.ylabel("Metric Score")
    plt.legend()
    plt.grid(True)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    
    return df_results

# ==========================================
# TIER 2: PERMUTATION IMPORTANCE
# ==========================================

def plot_permutation_importance(fitted_models, X_test, y_test, output_path="results/permutation_importance.png"):
    """
    Computes and plots model-agnostic feature importance using the permutation 
    method for the top 3 models.
    """
    num_models = len(fitted_models)
    fig, axes = plt.subplots(1, num_models, figsize=(6 * num_models, 6), sharey=True)
    
    # Handle single model case for subplot indexing
    if num_models == 1:
        axes = [axes]

    for i, (name, model) in enumerate(fitted_models.items()):
        # Run permutation importance (10 repeats for stability)
        result = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        
        # Select top 8 features by mean importance
        sorted_idx = result.importances_mean.argsort()[-8:]
        
        # Plotting feature importance distributions
        axes[i].boxplot(
            result.importances[sorted_idx].T,
            vert=False,
            labels=X_test.columns[sorted_idx]
        )
        axes[i].set_title(f"Permutation Importance: {name}")
        axes[i].set_xlabel("Decrease in Accuracy")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

# ==========================================
# TIER 3: MODEL SELECTOR FRAMEWORK
# ==========================================

class ModelSelector:
    """
    A framework to manage model configurations via external files 
    for scalable Machine Learning experiments.
    """
    def __init__(self, config_dict=None):
        # Default configuration if none provided
        self.config = config_dict or {
            "experiment_name": "Default_Run",
            "models_to_test": ["RandomForest", "LogisticRegression"],
            "cv_folds": 5
        }

    def save_config(self, filepath="results/config.json"):
        """Saves current experiment parameters to a JSON file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.config, f, indent=4)
        print(f"Configuration saved to {filepath}")

    def generate_readme(self, results_summary):
        """Generates a professional README report for the experiment."""
        report_path = "results/README_Challenge.md"
        with open(report_path, "w") as f:
            f.write(f"# Experiment Report: {self.config['experiment_name']}\n\n")
            f.write("## Configuration\n")
            f.write(f"- CV Folds: {self.config['cv_folds']}\n")
            f.write(f"- Models: {', '.join(self.config['models_to_test'])}\n\n")
            f.write("## Summary Statistics\n")
            f.write(results_summary)
        print(f"Report generated at {report_path}")

# ==========================================
# EXAMPLE INTEGRATION (for local testing)
# ==========================================
if __name__ == "__main__":
    # This block is for manual testing of the extensions
    print("Challenge Extensions module loaded successfully.")