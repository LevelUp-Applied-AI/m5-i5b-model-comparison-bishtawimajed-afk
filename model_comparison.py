"""
Module 5 Week B — Integration Task: Model Comparison & Decision Memo

Module 5 culminating deliverable. Compare 6 model configurations using
5-fold stratified cross-validation, produce PR curves and calibration
plots, log experiments, persist the best model, and demonstrate what
tree-based models capture that linear models cannot.

Complete the 9 functions below. See the integration guide for task-by-task
detail.
Run with:  python model_comparison.py
Tests:     pytest tests/ -v
"""

import os
from datetime import datetime

# Use a non-interactive matplotlib backend so plots save cleanly in CI
# and on headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             make_scorer, precision_score, recall_score,
                             f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from challenge_extensions import optimize_threshold, plot_permutation_importance, ModelSelector

NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]


def load_and_preprocess(filepath="data/telecom_churn.csv", random_state=42):
  # Load the dataset from the provided CSV path
    df = pd.read_csv(filepath)
    
    # Select only the specified numeric features for X and the target for y
    X = df[NUMERIC_FEATURES]
    y = df['churned']
    
    # Split into 80% training and 20% testing sets
    # Using stratify=y ensures the 16% churn rate is preserved in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.20, 
        random_state=random_state, 
        stratify=y
    )
    
    return X_train, X_test, y_train, y_test


def define_models():
    # Build a Pipeline for each model. LR pipelines include
    #       StandardScaler; tree pipelines use 'passthrough' for the
    #       scaler step. All models with randomness use random_state=42.
   # Define exactly 6 model configurations wrapped in sklearn Pipelines
    # Logistic Regression requires scaling, while tree-based models use 'passthrough'
    models = {
        'Dummy': Pipeline([
            ('scaler', 'passthrough'),
            ('model', DummyClassifier(strategy='most_frequent'))
        ]),
        
        'LR_default': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        
        'LR_balanced': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        
        'DT_depth5': Pipeline([
            ('scaler', 'passthrough'),
            ('model', DecisionTreeClassifier(max_depth=5, random_state=42))
        ]),
        
        'RF_default': Pipeline([
            ('scaler', 'passthrough'),
            ('model', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
        ]),
        
        'RF_balanced': Pipeline([
            ('scaler', 'passthrough'),
            ('model', RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42))
        ])
    }
    
    return models


# --- Task 3: Run Cross-Validation ---
def run_cv_comparison(models, X, y, n_splits=5, random_state=42):
    """Run 5-fold stratified cross-validation for all models."""
    
    # Initialize the splitter with shuffle=True as required
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results_list = []

    for name, model in models.items():
        # Dictionaries to store fold scores
        metrics = {
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': [],
            'pr_auc': []
        }
        
        for train_idx, val_idx in skf.split(X, y):
            X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
            y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]
            
            # Fit and predict
            model.fit(X_train_cv, y_train_cv)
            y_pred = model.predict(X_val_cv)
            y_proba = model.predict_proba(X_val_cv)[:, 1]
            
            # Append metrics for each fold
            metrics['accuracy'].append(accuracy_score(y_val_cv, y_pred))
            metrics['precision'].append(precision_score(y_val_cv, y_pred, zero_division=0))
            metrics['recall'].append(recall_score(y_val_cv, y_pred, zero_division=0))
            metrics['f1'].append(f1_score(y_val_cv, y_pred, zero_division=0))
            metrics['pr_auc'].append(average_precision_score(y_val_cv, y_proba))
            
        # Task 3 requires specific naming: metric_mean and metric_std
        res = {'model': name}
        for m_name in metrics.keys():
            res[f'{m_name}_mean'] = np.mean(metrics[m_name])
            res[f'{m_name}_std'] = np.std(metrics[m_name])
            
        results_list.append(res)
    
    return pd.DataFrame(results_list)


def save_comparison_table(results_df, output_path="results/comparison_table.csv"):
    # Convert string path to a directory path
    outdir = os.path.dirname(output_path)
    
    # Create directory if it doesn't exist (and if outdir is not empty)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        
    # Save to CSV
    results_df.to_csv(output_path, index=False)

def plot_pr_curves_top3(models, X_test, y_test, output_path="results/pr_curves.png"):
    # 1. Compute PR-AUC for each fitted model on the test set
    scores = {}
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        scores[name] = average_precision_score(y_test, y_proba)
    
    # 2. Select the top 3 models by PR-AUC score
    top_3_names = sorted(scores, key=scores.get, reverse=True)[:3]
    
    # 3. Create the figure and plot each curve on the same axes
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for name in top_3_names:
        PrecisionRecallDisplay.from_estimator(
            models[name], X_test, y_test, ax=ax, name=name
        )
    
    # 4. Set title, save the plot, and close the figure
    ax.set_title("Precision-Recall Curves (Top 3 Models)")
    
    # Ensure directory exists before saving (to avoid the Task 4 error)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.savefig(output_path)
    plt.close(fig)

def plot_calibration_top3(models, X_test, y_test, output_path="results/calibration.png"):

    # 1. Compute PR-AUC for each model to find the same top 3 as Task 5
    scores = {}
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        scores[name] = average_precision_score(y_test, y_proba)
    
    # 2. Select the top 3 names
    top_3_names = sorted(scores, key=scores.get, reverse=True)[:3]
    
    # 3. Create the figure for calibration plots
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot the "Perfectly Calibrated" diagonal line
    ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    
    # 4. Plot each of the top 3 models using CalibrationDisplay
    for name in top_3_names:
        CalibrationDisplay.from_estimator(
            models[name], X_test, y_test, ax=ax, name=name, n_bins=10
        )
    
    # 5. Add title, save, and close
    ax.set_title("Calibration Plots (Top 3 Models)")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    plt.savefig(output_path)
    plt.close(fig)

def save_best_model(best_model, output_path="results/best_model.joblib"):

    """Persist the best model to disk with joblib.



    Args:

        best_model: A fitted sklearn Pipeline.

        output_path: Destination path.

    """

    # Ensure directory exists

    directory = os.path.dirname(output_path)

    if directory:

        os.makedirs(directory, exist_ok=True)

        

    # Call dump to save the fitted Pipeline

    dump(best_model, output_path)





def log_experiment(results_df, output_path="results/experiment_log.csv"):

    """Log all model results with timestamps.



    Produces a CSV with columns: model_name, accuracy, precision, recall,

    f1, pr_auc, timestamp. One row per model. The timestamp records WHEN

    the experiment was run (ISO format).



    Args:

        results_df: DataFrame from run_cv_comparison().

        output_path: Destination path.

    """

    # Create the log DataFrame using mean values from results_df

    log_df = pd.DataFrame({

        'model_name': results_df['model'],

        'accuracy': results_df['accuracy_mean'],

        'precision': results_df['precision_mean'],

        'recall': results_df['recall_mean'],

        'f1': results_df['f1_mean'],

        'pr_auc': results_df['pr_auc_mean']

    })

    

    # Add a timestamp column with the current time in ISO format

    log_df['timestamp'] = datetime.now().isoformat()

    

    # Ensure directory exists

    directory = os.path.dirname(output_path)

    if directory:

        os.makedirs(directory, exist_ok=True)

        

    # Save to CSV

    log_df.to_csv(output_path, index=False)


def find_tree_vs_linear_disagreement(rf_model, lr_model, X_test, y_test,
                                     feature_names, min_diff=0.15):
    """Find ONE test sample where RF and LR predicted probabilities differ most."""
    
    # 1. Get predicted probabilities for churn=1 (index 1)
    rf_probas = rf_model.predict_proba(X_test)[:, 1]
    lr_probas = lr_model.predict_proba(X_test)[:, 1]
    
    # 2. Compute absolute difference
    diffs = np.abs(rf_probas - lr_probas)
    
    # 3. Find the index of the maximum difference
    max_diff_idx = np.argmax(diffs)
    max_diff_val = diffs[max_diff_idx]
    
    # 4. Check if the maximum difference meets the min_diff threshold
    if max_diff_val >= min_diff:
        # Get the original index from the DataFrame
        sample_idx = X_test.index[max_diff_idx]
        
        # Prepare the dictionary with the 6 required fields
        disagreement_dict = {
            'sample_idx': int(sample_idx),
            'feature_values': X_test.iloc[max_diff_idx].to_dict(),
            'rf_proba': float(rf_probas[max_diff_idx]),
            'lr_proba': float(lr_probas[max_diff_idx]),
            'prob_diff': float(max_diff_val),
            'true_label': int(y_test.iloc[max_diff_idx])
        }
        return disagreement_dict
    
    return None

def main():
    """Orchestrate all 9 integration tasks. Run with: python model_comparison.py"""
    os.makedirs("results", exist_ok=True)

    # Task 1: Load + split
    result = load_and_preprocess()
    if not result:
        print("load_and_preprocess not implemented. Exiting.")
        return
    X_train, X_test, y_train, y_test = result
    print(f"Data: {len(X_train)} train, {len(X_test)} test, "
          f"churn rate: {y_train.mean():.2%}")

    # Task 2: Define models
    models = define_models()
    if not models:
        print("define_models not implemented. Exiting.")
        return
    print(f"\n{len(models)} model configurations defined: {list(models.keys())}")

    # Task 3: Cross-validation comparison
    results_df = run_cv_comparison(models, X_train, y_train)
    if results_df is None:
        print("run_cv_comparison not implemented. Exiting.")
        return
    print("\n=== Model Comparison Table (5-fold CV) ===")
    print(results_df.to_string(index=False))

    # Task 4: Save comparison table
    save_comparison_table(results_df)

    # Fit all models on full training set for plots + persistence
    fitted_models = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline

    # Task 5: PR curves (top 3)
    plot_pr_curves_top3(fitted_models, X_test, y_test)

    # Task 6: Calibration plot (top 3)
    plot_calibration_top3(fitted_models, X_test, y_test)

    # Task 7: Save best model
    best_name = results_df.sort_values("pr_auc_mean", ascending=False).iloc[0]["model"]
    print(f"\nBest model by PR-AUC: {best_name}")
    save_best_model(fitted_models[best_name])

    # Task 8: Experiment log
    log_experiment(results_df)

    # Task 9: Tree-vs-linear disagreement
    rf_pipeline = fitted_models["RF_default"]
    lr_pipeline = fitted_models["LR_default"]
    disagreement = find_tree_vs_linear_disagreement(
        rf_pipeline, lr_pipeline, X_test, y_test, NUMERIC_FEATURES
    )
    if disagreement:
        print(f"\n--- Tree-vs-linear disagreement (sample idx={disagreement['sample_idx']}) ---")
        print(f"  RF P(churn=1)={disagreement['rf_proba']:.3f}  "
              f"LR P(churn=1)={disagreement['lr_proba']:.3f}")
        print(f"  |diff| = {disagreement['prob_diff']:.3f}   "
              f"true label = {disagreement['true_label']}")

        # Save disagreement analysis to markdown
        md_lines = [
            "# Tree vs. Linear Disagreement Analysis",
            "",
            "## Sample Details",
            "",
            f"- **Test-set index:** {disagreement['sample_idx']}",
            f"- **True label:** {disagreement['true_label']}",
            f"- **RF predicted P(churn=1):** {disagreement['rf_proba']:.4f}",
            f"- **LR predicted P(churn=1):** {disagreement['lr_proba']:.4f}",
            f"- **Probability difference:** {disagreement['prob_diff']:.4f}",
            "",
            "## Feature Values",
            "",
        ]
        for feat, val in disagreement["feature_values"].items():
            md_lines.append(f"- **{feat}:** {val}")
        md_lines.extend([
            "",
            "## Structural Explanation",
            "",
            "<!-- Write 2-3 sentences explaining WHY these models disagree on this",
            "     sample. Point to a specific feature interaction, non-monotonic",
            "     relationship, or threshold effect the tree captured that the",
            "     linear model could not. -->",
            "",
        ])
        with open("results/tree_vs_linear_disagreement.md", "w") as f:
            f.write("\n".join(md_lines))
        print("  Saved to results/tree_vs_linear_disagreement.md")

    print("\n--- All results saved to results/ ---")
    print("Write your decision memo in the PR description (Task 10).")


# --- Running Challenge Extensions ---
    print("\n--- Running Tier 1 & 2 Extensions ---")
    
    # Tier 1: Threshold Optimization for the best model
    optimize_threshold(fitted_models[best_name], X_test, y_test)
    
    # Tier 2: Permutation Importance for top 3 models
    top_3_names = results_df.sort_values("pr_auc_mean", ascending=False).iloc[:3]["model"].tolist()
    top_3_fitted = {name: fitted_models[name] for name in top_3_names}
    plot_permutation_importance(top_3_fitted, X_test, y_test)
    
    # Tier 3: Save configuration
    selector = ModelSelector({"experiment_name": "Final_Churn_Analysis", "cv_folds": 5})
    selector.save_config()

if __name__ == "__main__":
    main()
