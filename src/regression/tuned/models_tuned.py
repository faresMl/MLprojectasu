"""ADR regression - tuned Models A, B, C.

Hyperparameter optimisation (team's ``tune_adr_models.py``)
    * Optimiser : GridSearchCV / RandomizedSearchCV on the TRAINING split only
    * CV        : GroupKFold (exact duplicate records never cross folds)
    * Metric    : RMSE  (scoring = neg_root_mean_squared_error)
    * The preprocessor is re-fitted inside every fold (Pipeline), so no
      validation-fold statistics leak into training.
    * The test split is never used for selection.

Search spaces (``SEARCHES``) and the best configurations kept before the test
evaluation (``APPROVED_PARAMETERS``) are imported unchanged from the team code.

Run:
    python -m src.regression.tuned.models_tuned              rebuild the 3 tuned
                                                              pipelines with the
                                                              best configurations
    python -m src.regression.tuned.models_tuned --show       print search spaces
    python -m src.regression.tuned.models_tuned --search decision_tree
                                   re-run one original search (slow; the team's
                                   script refuses to overwrite saved results)
"""

import argparse
import json
import os
import subprocess
import sys

from src.regression import REGRESSION_DIR
from src.regression.baseline.models import (
    ARTIFACT_DIR, fit_and_save, load_partitions, update_check_file,
)
from train_adr_baselines import MODEL_NAMES, create_model  # team code
from tune_adr_models import APPROVED_PARAMETERS, SCORING, SEARCHES, SELECTED_RUNS  # team code


def tuned_model(name):
    """Baseline estimator with the approved best hyperparameters applied."""
    return create_model(name).set_params(**APPROVED_PARAMETERS[name])


def train_tuned(names=None, data=None):
    names = names or list(MODEL_NAMES)
    data = data or load_partitions(("train", "validation"))
    rows = [fit_and_save(n, "Tuned", tuned_model(n), data) for n in names]
    update_check_file(rows)
    (ARTIFACT_DIR / "ADR_Approved_Parameters.json").write_text(
        json.dumps(APPROVED_PARAMETERS, indent=2, default=str), encoding="utf-8")
    return rows


def show_search_spaces():
    print(f"Optimisation metric: {SCORING}\n")
    for run, (model, tag, folds, n_iter, grid) in SEARCHES.items():
        kind = f"RandomizedSearchCV(n_iter={n_iter})" if n_iter else "GridSearchCV"
        chosen = " <- selected" if SELECTED_RUNS.get(model) == run else ""
        print(f"{run} [{model}, {kind}, {folds}-fold GroupKFold]{chosen}")
        for param, values in grid.items():
            print(f"    {param}: {values}")
    print("\nBest configurations used for the tuned models:")
    print(json.dumps(APPROVED_PARAMETERS, indent=2, default=str))


def run_original_search(run):
    """Delegate to the team's script so its results are reproduced exactly."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "tune_adr_models.py", "--stage", "tune", "--model", run]
    return subprocess.call(cmd, cwd=str(REGRESSION_DIR), env=env)


def main():
    parser = argparse.ArgumentParser(description="Tuned ADR models A, B, C.")
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="all")
    parser.add_argument("--show", action="store_true", help="print search spaces and best params")
    parser.add_argument("--search", choices=[*SEARCHES, "all"], help="re-run an original search")
    args = parser.parse_args()
    if args.show:
        show_search_spaces()
    elif args.search:
        sys.exit(run_original_search(args.search))
    else:
        train_tuned(None if args.model == "all" else [args.model])
        print(f"Saved in {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
