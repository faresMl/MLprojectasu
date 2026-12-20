"""
Trains the 3 baseline ADR regression models on the TRAINING set only:
- Model A: Decision Tree
- Model B: Random Forest
- Model C: XGBoost (Tweedie)

Run: python train_adr_baselines.py
IMPORTANT: The test set is NEVER touched here (prevents data leakage).
Existing saved results are protected so nothing gets overwritten by accident.
"""

# Built-in Python tools for saving JSON files and timing how long training takes
import json
import time

# joblib saves trained ML models to disk (.joblib files) so we don't have to retrain them
import joblib
import numpy as np
import pandas as pd

# Import the Decision Tree and Random Forest models from scikit-learn
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Import the regression scoring metrics: MAE, MSE, and R2
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import paths, random seed (42), and helper functions from adr_preprocessing.py
from adr_preprocessing import (
    FINAL_DIR, RANDOM_STATE, INDEX_COLUMN, read_processed, verify_processed,
)

# Folder and CSV file where baseline results will be saved
BASELINE_DIR = FINAL_DIR / "Baseline"
BASELINE_PATH = BASELINE_DIR / "ADR_Final_Baseline_Results.csv"

# Maps internal code keys to clean display names for printing and tables
MODEL_NAMES = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "xgboost": "XGBoost"}


def create_model(name):
    """Build a fresh, untrained model using the official baseline settings."""

    if name == "decision_tree":
        # 1 single tree that splits data using yes/no rules.
        # criterion="squared_error": picks splits that minimize squared price errors.
        # random_state=42: guarantees the exact same results every time we run it.
        return DecisionTreeRegressor(criterion="squared_error", random_state=RANDOM_STATE)

    if name == "random_forest":
        # Team of 100 independent trees built in parallel, then averaged (Bagging).
        # n_jobs=-1: uses all CPU cores to train faster.
        return RandomForestRegressor(criterion="squared_error", random_state=RANDOM_STATE, n_jobs=-1)

    if name == "xgboost":
        # Team of small trees built ONE BY ONE, where each tree fixes the previous tree's mistakes (Boosting).
        # objective="reg:tweedie" with power=1.5: designed for right-skewed prices that include exact zeros
        # (free rooms) and can NEVER be negative — guarantees zero negative predictions without manual clipping.
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:tweedie", tweedie_variance_power=1.5,
                            random_state=RANDOM_STATE, n_jobs=-1)

    # Safety check: crash immediately if someone types a wrong model name
    raise ValueError(f"Unknown model: {name}")


def calculate_metrics(y_true, y_pred, prefix):
    """Calculate the exact same error scores (MAE, MSE, RMSE, R2) for every model."""
    y_pred = np.asarray(y_pred)

    # Safety check: make sure no prediction is NaN or infinity
    assert np.isfinite(y_pred).all(), "Invalid predictions."

    # MSE = average of squared errors (punishes big mistakes heavily)
    mse = mean_squared_error(y_true, y_pred)

    return {
        # MAE = average dollar error (easy to understand, e.g., off by ~$10)
        f"{prefix}_MAE": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_MSE": float(mse),
        # RMSE = square root of MSE (back in dollar units; our main selection metric)
        f"{prefix}_RMSE": float(np.sqrt(mse)),
        # R2 = how much of the price variation the model explains (closer to 1.0 is better)
        f"{prefix}_R2": float(r2_score(y_true, y_pred)),
        # Extra sanity checks: did the model predict any impossible negative room prices?
        f"{prefix}_Negative_Predictions": int(np.sum(y_pred < 0)),
        f"{prefix}_Minimum_Prediction": float(y_pred.min()),
        f"{prefix}_Maximum_Prediction": float(y_pred.max()),
    }


def add_gaps(row):
    """
    Check for OVERFITTING by comparing Train vs Validation scores.
    - A big gap means the model memorized the training data instead of learning general rules.
    """
    row["R2_Gap"] = row["Train_R2"] - row["Validation_R2"]
    row["RMSE_Gap"] = row["Validation_RMSE"] - row["Train_RMSE"]
    return row


def write_json(path, value):
    """Save settings to a JSON file, safely converting NumPy numbers into normal Python types."""
    def safe(v):
        if isinstance(v, dict):
            return {k: safe(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [safe(x) for x in v]
        if isinstance(v, np.generic):
            return safe(v.item())
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v
    path.write_text(json.dumps(safe(value), indent=4, default=str, allow_nan=False), encoding="utf-8")


def protect_output(directory):
    """Safety lock: stop with an error if baseline results already exist so we don't overwrite them."""
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Existing results protected: {directory}")
    directory.mkdir(parents=True, exist_ok=True)


def main():
    # Step 1: Verify the processed train and validation files still match raw H2.csv
    verify_processed(("train", "validation"))

    # Step 2: Load ONLY train and validation sets (test set is NOT loaded)
    X_train, y_train, train_ids = read_processed("train")
    X_val, y_val, val_ids = read_processed("validation")

    # Safety checks:
    # 1. No booking ID appears in both train and validation (zero overlap)
    # 2. Train and validation have the exact same columns in the exact same order
    assert set(train_ids).isdisjoint(val_ids)
    assert list(X_train.columns) == list(X_val.columns)

    # Step 3: Build all 3 fresh, untrained baseline models
    models = {name: create_model(name) for name in MODEL_NAMES}

    # Make sure we don't overwrite already-saved baseline files
    protect_output(BASELINE_DIR)

    results = []
    hyperparameters = {}

    # Table to store each model's predictions next to the real ADR on the validation set
    predictions = pd.DataFrame({INDEX_COLUMN: val_ids, "Actual_ADR": y_val})

    # Step 4: Loop through all 3 models using the exact same training and scoring steps
    for name, model in models.items():
        # Start timer, train the model on TRAINING data only, then stop timer
        start = time.perf_counter()
        model.fit(X_train, y_train)  # Training data only.
        elapsed = time.perf_counter() - start

        # Predict prices on both train (to check overfitting) and validation (to score performance)
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        # Collect all scores, training time, and overfitting gaps into one summary row
        row = add_gaps({
            "Model": name,
            "Criterion_or_Objective": "reg:tweedie" if name == "xgboost" else "squared_error",
            "Training_Rows": len(X_train),
            "Validation_Rows": len(X_val),
            "Processed_Features": X_train.shape[1],
            "Training_Time_Seconds": elapsed,
            **calculate_metrics(y_train, train_pred, "Train"),
            **calculate_metrics(y_val, val_pred, "Validation"),
        })
        results.append(row)

        # Save validation predictions and model settings
        predictions[name] = val_pred
        hyperparameters[name] = model.get_params()

        # Save the trained model to disk as a .joblib file
        joblib.dump(model, BASELINE_DIR / f"ADR_{name}_Final_Baseline.joblib")

        # For XGBoost, also save its internal booster settings for full reproducibility
        if name == "xgboost":
            (BASELINE_DIR / "ADR_XGBoost_Internal_Config.json").write_text(
                model.get_booster().save_config(), encoding="utf-8")

        print(f"{MODEL_NAMES[name]}: validation RMSE={row['Validation_RMSE']:.4f}")

    # Step 5: Sort models from best (lowest Validation RMSE) to worst and save all outputs
    table = pd.DataFrame(results).sort_values("Validation_RMSE")
    table.to_csv(BASELINE_PATH, index=False)
    predictions.to_csv(BASELINE_DIR / "ADR_Final_Baseline_Predictions.csv", index=False)
    write_json(BASELINE_DIR / "ADR_Final_Baseline_Hyperparameters.json", hyperparameters)

    # Print the final baseline comparison table
    print(table[["Model", "Validation_MAE", "Validation_RMSE", "Validation_R2"]].to_string(index=False))
    print("Baselines saved. No tuning, clipping or test evaluation.")


# Only run main() if this file is executed directly (skipped when imported by other files)
if __name__ == "__main__":
    main()