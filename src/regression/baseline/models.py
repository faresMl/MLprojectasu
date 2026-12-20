"""
Wrapper used by main.py and the Streamlit GUI to train and save the 3 baseline models:
- Model A: Decision Tree Regressor (criterion = squared_error)
- Model B: Random Forest Regressor (100 trees, default settings)
- Model C: XGBoost Regressor       (objective = reg:tweedie, variance power = 1.5)

WHAT THIS FILE ADDS:
Wraps each model inside a full scikit-learn Pipeline (Preprocessor -> Model),
fits it on the TRAINING split only, scores it on VALIDATION, and saves the full
pipeline to artifacts/regression/ so the GUI can predict raw bookings directly.

The test split is NEVER touched here.

Run:
    python -m src.regression.baseline.models                  (trains all 3)
    python -m src.regression.baseline.models --model xgboost  (trains 1 model)
"""

# Command-line argument parser, JSON writer, and timer
import argparse
import json
import time

# joblib saves the full pipeline; Pipeline chains preprocessing + model into one object
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

# Import project root, preprocessor builder, split loader, and the team's baseline functions
from src.regression import PROJECT_ROOT
from src.regression.preprocessing import build_adr_preprocessor, load_partitions
from train_adr_baselines import MODEL_NAMES, calculate_metrics, create_model  # team code

# Where the saved .joblib pipelines and validation check table live
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "regression"
CHECK_FILE = ARTIFACT_DIR / "ADR_Artifact_Validation_Check.csv"

# Letters (A, B, C) used to label the 3 models in the report and GUI
MODEL_LETTERS = {"decision_tree": "A", "random_forest": "B", "xgboost": "C"}


def artifact_path(name, config):
    """Build the output filename, e.g. ADR_xgboost_Baseline_Pipeline.joblib."""
    return ARTIFACT_DIR / f"ADR_{name}_{config}_Pipeline.joblib"


def make_pipeline(model):
    """
    Glue a fresh preprocessor and model into one single Pipeline object.
    WHY?
    1. Prevents data leakage: calling pipe.fit(X_train, y_train) fits imputation,
       scaling, and encoding on X_train ONLY.
    2. Easy inference: the GUI can pass raw booking inputs directly into pipe.predict().
    3. sparse_threshold=0 forces a normal (dense) array so all 3 models get the exact same format.
    """
    return Pipeline([
        ("preprocessor", build_adr_preprocessor().set_params(sparse_threshold=0)),
        ("model", model),
    ])


def fit_and_save(name, config, model, data):
    """Train one pipeline on train data, score it on validation data, and save it to disk."""
    X_train, y_train = data["train"]
    X_val, y_val = data["validation"]

    # Build the combined preprocessor + model pipeline
    pipe = make_pipeline(model)

    # Fit on TRAINING data only and measure how long it took
    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    seconds = time.perf_counter() - start

    # Score the pipeline on train and validation splits
    row = {
        "Model": MODEL_NAMES[name], "Model_Key": name, "Letter": MODEL_LETTERS[name],
        "Configuration": config, "Training_Time_Seconds": round(seconds, 2),
        **calculate_metrics(y_train, pipe.predict(X_train), "Train"),
        **calculate_metrics(y_val, pipe.predict(X_val), "Validation"),
    }

    # Create artifacts/regression/ folder if needed and save the trained pipeline
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, artifact_path(name, config))

    # Print a quick summary line with Validation MAE, RMSE, R2, and training time
    print(f"Model {row['Letter']} {MODEL_NAMES[name]:14s} {config:8s} "
          f"val MAE={row['Validation_MAE']:.3f} RMSE={row['Validation_RMSE']:.3f} "
          f"R2={row['Validation_R2']:.4f} ({seconds:.1f}s) -> {artifact_path(name, config).name}")
    return row


def update_check_file(rows):
    """Update the validation check CSV without creating duplicate rows for the same model."""
    new = pd.DataFrame(rows)
    if CHECK_FILE.exists():
        old = pd.read_csv(CHECK_FILE)
        # Keep old rows for other models/configs, replace only the ones we just retrained
        keep = ~(old["Model_Key"] + old["Configuration"]).isin(new["Model_Key"] + new["Configuration"])
        new = pd.concat([old[keep], new], ignore_index=True)
    new.to_csv(CHECK_FILE, index=False)


def train_baselines(names=None, data=None):
    """Train all requested baseline models (default: all 3) and save their parameters."""
    names = names or list(MODEL_NAMES)

    # Load ONLY train and validation splits (never test)
    data = data or load_partitions(("train", "validation"))

    # Train and save each baseline pipeline
    rows = [fit_and_save(n, "Baseline", create_model(n), data) for n in names]

    # Record validation metrics and exact baseline parameters to disk
    update_check_file(rows)
    (ARTIFACT_DIR / "ADR_Baseline_Parameters.json").write_text(
        json.dumps({n: create_model(n).get_params() for n in MODEL_NAMES}, indent=2, default=str),
        encoding="utf-8")
    return rows


def main():
    """Handle command-line flags like --model xgboost or --model all."""
    parser = argparse.ArgumentParser(description="Train the baseline ADR models A, B, C.")
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="all")
    args = parser.parse_args()
    train_baselines(None if args.model == "all" else [args.model])
    print(f"Saved in {ARTIFACT_DIR}")


# Only run when executed directly via terminal / main.py
if __name__ == "__main__":
    main()