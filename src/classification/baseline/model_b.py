# ============================================================
# DECISION TREE CLASSIFIER - BASELINE (MODEL B)
# ============================================================

import argparse

from sklearn.tree import DecisionTreeClassifier

from src.classification.evaluation import run_baseline_experiment
from src.classification.preprocessing import SEED


MODEL_NAME = "decision_tree"


def create_model():
    """Return baseline DecisionTreeClassifier estimator."""
    return DecisionTreeClassifier(random_state=SEED)


def main():
    parser = argparse.ArgumentParser(description="Baseline Decision Tree classifier")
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