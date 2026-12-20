# ============================================================
# RANDOM FOREST CLASSIFIER - BASELINE (MODEL C)
# ============================================================

import argparse

from sklearn.ensemble import RandomForestClassifier

from src.classification.evaluation import run_baseline_experiment
from src.classification.preprocessing import SEED


MODEL_NAME = "random_forest"


def create_model():
    """Return baseline RandomForestClassifier estimator."""
    return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)


def main():
    parser = argparse.ArgumentParser(description="Baseline Random Forest classifier")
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