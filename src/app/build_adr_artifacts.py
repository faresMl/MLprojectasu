"""
Shortcut script used by the GUI "Build / train" tab to rebuild the 6 saved ADR
pipelines (3 baseline + 3 tuned) into artifacts/regression/.

WHAT THIS FILE DOES:
- Delegates all real training work to src/regression/baseline/models.py and
  src/regression/tuned/models_tuned.py.
- Uses ONLY the train and validation splits (no hyperparameter search, no test data).

Run:
    python -m app.build_adr_artifacts                          (rebuild all 6)
    python -m app.build_adr_artifacts --model xgboost --config Tuned
"""

# Command-line argument parser for selecting a specific model and/or config
import argparse

# Reuse the baseline runner, model list, and train/validation partition loader
from src.regression.baseline.models import MODEL_NAMES, load_partitions, train_baselines

# Reuse the tuned pipeline runner
from src.regression.tuned.models_tuned import train_tuned


def main():
    """Parse CLI flags, load train/validation splits, and rebuild requested pipelines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="all")
    parser.add_argument("--config", choices=["Baseline", "Tuned", "all"], default="all")
    args = parser.parse_args()

    # None means "all 3 models" (Decision Tree, Random Forest, XGBoost)
    names = None if args.model == "all" else [args.model]

    # Load only train and validation data — the held-out test split is never touched here
    data = load_partitions(("train", "validation"))

    if args.config in ("Baseline", "all"):
        train_baselines(names, data)
    if args.config in ("Tuned", "all"):
        train_tuned(names, data)


# Only run when executed as a script/module (skipped if imported)
if __name__ == "__main__":
    main()