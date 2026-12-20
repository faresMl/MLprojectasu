# ============================================================
# CANCELLATION CLASSIFICATION - SHARED PIPELINE & EVALUATION
# ============================================================

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline

from src.classification.preprocessing import (
    ARTIFACTS,
    FEATURES,
    OUT,
    build_preprocessor,
    load_prepared_splits,
)


# ============================================================
# 1. UTILITIES & PIPELINE BUILDER
# ============================================================

def save_json(path, value):
    """Write JSON metadata to disk with consistent formatting."""
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def build_pipeline(classifier, features=FEATURES, reduction="original"):
    """Create preprocessing + optional reduction (PCA/LDA) + classifier pipeline."""
    steps = [("preprocess", build_preprocessor(features))]
    if reduction == "PCA":
        steps.append(("reduce", PCA(n_components=0.95, svd_solver="full")))
    elif reduction == "LDA":
        steps.append(("reduce", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("classifier", clone(classifier)))
    return Pipeline(steps)


# ============================================================
# 2. METRICS, PLOTS & ARTIFACT SAVING
# ============================================================

def evaluate_classifier(model, X, y):
    """Compute binary classification metrics and confusion counts."""
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_classification_eval(model, X, y, out_dir, prefix):
    """Save confusion matrix, ROC curve, and precision-recall curve plots."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, display in [
        ("confusion", ConfusionMatrixDisplay),
        ("roc", RocCurveDisplay),
        ("precision_recall", PrecisionRecallDisplay),
    ]:
        fig, ax = plt.subplots(figsize=(6, 5))
        if label == "confusion":
            display.from_estimator(model, X, y, labels=[0, 1], ax=ax)
        else:
            display.from_estimator(model, X, y, ax=ax)
        ax.set_title(f"{prefix}: {label}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{prefix}_{label}.png", dpi=130)
        plt.close(fig)


def save_model_artifact(
    pipeline, model_name, variant, features, val_metrics, artifact_path, extra=None
):
    """Serialize fitted pipeline and metadata bundle via joblib."""
    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "features": list(features),
        "model": model_name,
        "variant": variant,
        "validation_metrics": val_metrics,
        **(extra or {}),
    }
    joblib.dump(payload, artifact_path)


# ============================================================
# 3. BASELINE & TUNED EXPERIMENT RUNNERS
# ============================================================

def run_baseline_experiment(model_name, estimator, jobs=1, save_plots=True):
    """Run 3-fold group-aware CV + fit on training data and evaluate on train/validation."""
    bundle = load_prepared_splits()
    X_train, y_train = bundle["X_train"], bundle["y_train"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]
    cv = bundle["cv"]

    out_dir = OUT / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_pipeline(estimator)
    start = time.perf_counter()
    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="f1", n_jobs=jobs, error_score="raise"
    )
    model.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    train_metrics = evaluate_classifier(model, X_train, y_train)
    val_metrics = evaluate_classifier(model, X_val, y_val)

    row = {
        "model": model_name,
        "variant": "baseline",
        "cv_f1_mean": float(np.mean(cv_scores)),
        "cv_f1_std": float(np.std(cv_scores)),
        "train_seconds": float(elapsed),
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **val_metrics,
    }

    pd.DataFrame([row]).to_csv(out_dir / f"{model_name}_baseline_metrics.csv", index=False)
    save_json(
        out_dir / f"{model_name}_baseline_parameters.json",
        {
            "features": FEATURES,
            "parameters": estimator.get_params(),
            "cv_fold_f1": [float(s) for s in cv_scores],
        },
    )

    if save_plots:
        plot_classification_eval(model, X_val, y_val, out_dir, f"{model_name}_baseline_validation")

    artifact_path = ARTIFACTS / f"{model_name}_baseline.joblib"
    save_model_artifact(model, model_name, "baseline", FEATURES, val_metrics, artifact_path)

    print(f"\n[{model_name} - baseline]")
    print(f"CV F1: {row['cv_f1_mean']:.4f} +/- {row['cv_f1_std']:.4f}")
    print(
        f"Validation -> F1: {val_metrics['f1']:.4f}, "
        f"ROC-AUC: {val_metrics['roc_auc']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}"
    )
    print(f"Saved artifact: {artifact_path}")
    return model, row


def run_tuned_experiment(
    model_name, estimator, param_grid, jobs=2, eval_test=False, save_plots=True
):
    """Run GridSearchCV on group-aware folds, evaluate on validation, and optionally test once."""
    bundle = load_prepared_splits()
    X_train, y_train = bundle["X_train"], bundle["y_train"]
    X_val, y_val = bundle["X_val"], bundle["y_val"]
    X_test, y_test = bundle["X_test"], bundle["y_test"]
    cv = bundle["cv"]

    out_dir = OUT / "tuned"
    out_dir.mkdir(parents=True, exist_ok=True)

    search = GridSearchCV(
        build_pipeline(estimator),
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=jobs,
        error_score="raise",
        refit=True,
    )

    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    best = search.best_estimator_
    cv_scores = [
        float(search.cv_results_[f"split{i}_test_score"][search.best_index_])
        for i in range(len(cv))
    ]

    train_metrics = evaluate_classifier(best, X_train, y_train)
    val_metrics = evaluate_classifier(best, X_val, y_val)

    row = {
        "model": model_name,
        "variant": "tuned",
        "cv_f1_mean": float(np.mean(cv_scores)),
        "cv_f1_std": float(np.std(cv_scores)),
        "train_seconds": float(elapsed),
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **val_metrics,
    }

    pd.DataFrame([row]).to_csv(out_dir / f"{model_name}_tuned_metrics.csv", index=False)
    pd.DataFrame(search.cv_results_).to_csv(
        out_dir / f"{model_name}_grid_search.csv", index=False
    )
    save_json(out_dir / f"{model_name}_search_space.json", param_grid)
    save_json(
        out_dir / f"{model_name}_tuned_parameters.json",
        {
            "features": FEATURES,
            "parameters": search.best_params_,
            "cv_fold_f1": cv_scores,
        },
    )

    baseline_csv = OUT / "baseline" / f"{model_name}_baseline_metrics.csv"
    if baseline_csv.exists():
        baseline_df = pd.read_csv(baseline_csv)
        pd.concat([baseline_df, pd.DataFrame([row])], ignore_index=True).to_csv(
            out_dir / f"{model_name}_baseline_vs_tuned.csv", index=False
        )

    if save_plots:
        plot_classification_eval(best, X_val, y_val, out_dir, f"{model_name}_tuned_validation")

    extra = {"best_params": search.best_params_}
    final_model = best

    if eval_test:
        # Refit once on full development set (train + validation) and evaluate held-out test once.
        dev_idx = np.concatenate([bundle["tr_idx"], bundle["va_idx"]])
        final_model = clone(best)
        final_model.fit(bundle["X"].iloc[dev_idx], bundle["y"].iloc[dev_idx])
        test_metrics = evaluate_classifier(final_model, X_test, y_test)
        save_json(out_dir / f"{model_name}_test_metrics.json", test_metrics)
        save_json(
            out_dir / f"{model_name}_test_classification_report.json",
            classification_report(
                y_test, final_model.predict(X_test), output_dict=True, zero_division=0
            ),
        )
        if save_plots:
            plot_classification_eval(
                final_model, X_test, y_test, out_dir, f"{model_name}_final_test"
            )
        extra["test_metrics"] = test_metrics
        print(
            f"Held-out Test -> F1: {test_metrics['f1']:.4f}, "
            f"ROC-AUC: {test_metrics['roc_auc']:.4f}, Accuracy: {test_metrics['accuracy']:.4f}"
        )

    artifact_path = ARTIFACTS / f"{model_name}_tuned.joblib"
    save_model_artifact(
        final_model, model_name, "tuned", FEATURES, val_metrics, artifact_path, extra=extra
    )

    print(f"\n[{model_name} - tuned]")
    print(f"Best params: {search.best_params_}")
    print(f"CV F1: {row['cv_f1_mean']:.4f} +/- {row['cv_f1_std']:.4f}")
    print(
        f"Validation -> F1: {val_metrics['f1']:.4f}, "
        f"ROC-AUC: {val_metrics['roc_auc']:.4f}, Accuracy: {val_metrics['accuracy']:.4f}"
    )
    print(f"Saved artifact: {artifact_path}")
    return final_model, row