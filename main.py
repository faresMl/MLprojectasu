"""Command-line entry point for the whole project (CSE382 - H2 City Hotel).

Every command runs the team's modules in src/ (nothing is re-implemented here).
Run from the project root with the virtual environment active:

    python main.py analyze                                   data checks + EDA tables/figures
    python main.py train    --task regression     --model all
    python main.py tune     --task classification --model random_forest
    python main.py evaluate --task all                       comparison tables for every task
    python main.py cluster  --algorithm kmeans [--tuned]
    python main.py reduce                                    PCA and LDA experiments
    python main.py predict  --task regression    [--row 123] predict a held-out TEST booking
    python main.py predict  --task classification
    python main.py app                                       start the Streamlit GUI
    python main.py test                                      run the smoke tests

Models
    regression     : decision_tree (A), random_forest (B), xgboost (C)
    classification : logistic (A), decision_tree (B), random_forest (C)
    clustering     : kmeans (A), gmm (B), dbscan (C)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")

REG_MODELS = ["decision_tree", "random_forest", "xgboost"]
CLS_MODELS = {"logistic": "model_a", "decision_tree": "model_b", "random_forest": "model_c"}
CLU_MODELS = {"kmeans": "model_a", "gmm": "model_b", "dbscan": "model_c"}


def run(module, *args):
    """Run ``python -m module args`` from the project root; stop on failure."""
    print(f"\n>>> python -m {module} {' '.join(args)}", flush=True)
    code = subprocess.call([sys.executable, "-m", module, *args], cwd=str(ROOT), env=ENV)
    if code:
        sys.exit(code)


def pick(requested, choices):
    return list(choices) if requested == "all" else [requested]


# ---------------------------------------------------------------- commands
def analyze(_):
    run("src.common.final_validation")
    run("src.common.eda")


def train(args):
    """Baseline (untuned) models."""
    if args.task in ("regression", "all"):
        model = args.model if args.model in REG_MODELS else "all"
        run("src.regression.baseline.models", "--model", model)
    if args.task in ("classification", "all"):
        for m in pick(args.model if args.model in CLS_MODELS else "all", CLS_MODELS):
            run(f"src.classification.baseline.{CLS_MODELS[m]}")
    if args.task in ("clustering", "all"):
        for m in pick(args.model if args.model in CLU_MODELS else "all", CLU_MODELS):
            run(f"src.clustering.baseline.{CLU_MODELS[m]}")


def tune(args):
    """Tuned models (search spaces and best configurations are documented in each module)."""
    if args.task in ("regression", "all"):
        model = args.model if args.model in REG_MODELS else "all"
        run("src.regression.tuned.models_tuned", "--model", model)
    if args.task in ("classification", "all"):
        for m in pick(args.model if args.model in CLS_MODELS else "all", CLS_MODELS):
            extra = ["--eval-test"] if m == "random_forest" and args.eval_test else []
            run(f"src.classification.tuned.{CLS_MODELS[m]}_tuned", *extra)
    if args.task in ("clustering", "all"):
        for m in pick(args.model if args.model in CLU_MODELS else "all", CLU_MODELS):
            if m == "dbscan":
                run("src.clustering.tuned.model_c_tuned", "--tune")
                run("src.clustering.tuned.model_c_tuned", "--final")
            else:
                run(f"src.clustering.tuned.{CLU_MODELS[m]}_tuned")


def classification_comparison():
    """One table with every classifier, baseline vs tuned (from the saved metric files)."""
    import pandas as pd

    out = ROOT / "outputs" / "classification"
    frames = []
    for m in CLS_MODELS:
        for variant, folder in (("baseline", "baseline"), ("tuned", "tuned")):
            path = out / folder / f"{m}_{variant}_metrics.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    if not frames:
        print("No classification metrics yet - run: python main.py train --task classification")
        return
    table = pd.concat(frames, ignore_index=True)
    cols = ["model", "variant", "cv_f1_mean", "cv_f1_std", "train_seconds", "accuracy", "precision",
            "recall", "f1", "roc_auc", "average_precision"]
    table = table[cols].rename(columns={c: f"validation_{c}" for c in cols[5:]})
    table = table.sort_values(["validation_f1", "validation_roc_auc"], ascending=False)
    table.to_csv(out / "classification_model_comparison.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = table.iloc[0]
    print(f"\nSelected (highest validation F1, tie-break ROC-AUC): {best['model']} {best['variant']}")


def evaluate(args):
    if args.task in ("regression", "all"):
        run("src.regression.evaluation")
    if args.task in ("classification", "all"):
        print("\n>>> classification comparison (validation split)")
        classification_comparison()
    if args.task in ("clustering", "all"):
        run("src.clustering.evaluation")


def cluster(args):
    for m in pick(args.algorithm, CLU_MODELS):
        if args.tuned:
            if m == "dbscan":
                run("src.clustering.tuned.model_c_tuned", "--final")
            else:
                run(f"src.clustering.tuned.{CLU_MODELS[m]}_tuned")
        else:
            run(f"src.clustering.baseline.{CLU_MODELS[m]}")


def reduce(_):
    run("src.dimensionality.pca")
    run("src.dimensionality.lda")


def predict(args):
    """Load the deployed pipeline and predict one booking from the held-out TEST split."""
    import joblib
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from src.common.common_preprocessing import prepare_common_data

    df, _ = prepare_common_data(ROOT / "data" / "raw" / "H2.csv")
    rng = np.random.default_rng(args.seed)
    if args.task == "regression":
        from src.regression.preprocessing import CATEGORICAL_FEATURES, FEATURES, FINAL_DIR

        split = pd.read_csv(FINAL_DIR / "ADR_Final_Split_Indices.csv")
        rows = split.loc[split["split"].eq("test"), "row_index"].to_numpy()
        row = args.row if args.row is not None else int(rng.choice(rows))
        X = df.loc[[row], FEATURES].copy()
        for c in CATEGORICAL_FEATURES:
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        pipe = joblib.load(ROOT / "artifacts" / "regression" / "ADR_xgboost_Tuned_Pipeline.joblib")
        pred = float(pipe.predict(X)[0])
        print(X.T.to_string(header=False))
        print(f"\nRow {row}: predicted ADR = {pred:.2f}   actual ADR = {df.loc[row, 'ADR']:.2f}"
              f"   (model: XGBoost tuned)")
    else:
        split = pd.read_csv(ROOT / "outputs" / "classification" / "split_rows.csv")
        rows = split.loc[split["split"].eq("test"), "row"].to_numpy()
        row = args.row if args.row is not None else int(rng.choice(rows))
        art = joblib.load(ROOT / "artifacts" / "classification" / "random_forest_tuned.joblib")
        X = df.loc[[row], art["features"]]
        prob = float(art["pipeline"].predict_proba(X)[0, 1])
        print(X.T.to_string(header=False))
        print(f"\nRow {row}: P(cancel) = {prob:.1%} -> {'CANCELED' if prob >= 0.5 else 'NOT canceled'}"
              f"   actual = {'CANCELED' if df.loc[row, 'IsCanceled'] else 'NOT canceled'}"
              f"   (model: Random Forest tuned)")


def app(_):
    subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py")],
                    cwd=str(ROOT), env=ENV)


def test(_):
    sys.exit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                             cwd=str(ROOT), env=ENV))


# ---------------------------------------------------------------- parser
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = ["regression", "classification", "clustering", "all"]
    models = sorted({*REG_MODELS, *CLS_MODELS, *CLU_MODELS, "all"})

    sub.add_parser("analyze", help="data validation + EDA").set_defaults(func=analyze)
    for name, func, text in (("train", train, "baseline models"), ("tune", tune, "tuned models")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--task", choices=tasks, default="all")
        p.add_argument("--model", choices=models, default="all")
        if name == "tune":
            p.add_argument("--eval-test", action="store_true",
                           help="classification: evaluate the selected model on the test split (once)")
        p.set_defaults(func=func)
    p = sub.add_parser("evaluate", help="comparison tables and figures")
    p.add_argument("--task", choices=tasks, default="all")
    p.set_defaults(func=evaluate)
    p = sub.add_parser("cluster", help="run a clustering algorithm")
    p.add_argument("--algorithm", choices=[*CLU_MODELS, "all"], default="all")
    p.add_argument("--tuned", action="store_true")
    p.set_defaults(func=cluster)
    sub.add_parser("reduce", help="PCA and LDA experiments").set_defaults(func=reduce)
    p = sub.add_parser("predict", help="predict a held-out test booking with the deployed model")
    p.add_argument("--task", choices=["regression", "classification"], required=True)
    p.add_argument("--row", type=int, help="original row index in H2.csv (default: random test row)")
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(func=predict)
    sub.add_parser("app", help="start the Streamlit GUI").set_defaults(func=app)
    sub.add_parser("test", help="run the smoke tests").set_defaults(func=test)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()