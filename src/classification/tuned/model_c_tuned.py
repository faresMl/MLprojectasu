# ============================================================
# RANDOM FOREST CLASSIFIER - TUNED (MODEL C)
# ============================================================

import argparse

from src.classification.baseline.model_c import MODEL_NAME, create_model
from src.classification.evaluation import run_tuned_experiment


PARAM_GRID = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [12, None],
    "classifier__min_samples_leaf": [1, 5],
}


def main():
    parser = argparse.ArgumentParser(description="Tuned Random Forest classifier")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel CV workers")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Refit on train+validation and evaluate held-out test set once",
    )
    parser.add_argument("--no-plots", action="store_true", help="Skip saving evaluation plots")
    args = parser.parse_args()

    run_tuned_experiment(
        MODEL_NAME,
        create_model(),
        PARAM_GRID,
        jobs=args.jobs,
        eval_test=args.eval_test,
        save_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()