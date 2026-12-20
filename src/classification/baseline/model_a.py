# ============================================================
# LOGISTIC REGRESSION CLASSIFIER - BASELINE (MODEL A)
# ============================================================

import argparse

from sklearn.linear_model import LogisticRegression

from src.classification.evaluation import run_baseline_experiment
from src.classification.preprocessing import SEED


MODEL_NAME = "logistic"


def create_model():
    """Return baseline LogisticRegression estimator."""
    return LogisticRegression(max_iter=1000, random_state=SEED)


def main():
    parser = argparse.ArgumentParser(description="Baseline Logistic Regression classifier")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CV workers")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving evaluation plots")
    args = parser.parse_args()

    run_baseline_experiment(
        MODEL_NAME,
        create_model(),
        jobs=args.jobs,
        save_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()