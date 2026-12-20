# ============================================================
# PCA - EXPLAINED VARIANCE & WITH/WITHOUT-PCA MODEL COMPARISON
# ============================================================
#
# Uses the classification feature policy, group-aware split and pipeline
# builder from src.classification (no logic is duplicated):
#   * PCA is fitted inside the pipeline on the TRAINING split only.
#   * Models are compared on the VALIDATION split (the test split is untouched).
#
# The regression (ADR) PCA study already exists in
# src/ADR_Submission_20261219_012052/outputs/ADR_Final/PCA.
#
# Run:  python -m src.dimensionality.pca

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.classification.baseline.model_a import create_model as create_logistic
from src.classification.baseline.model_b import create_model as create_tree
from src.classification.evaluation import build_pipeline, evaluate_classifier
from src.classification.preprocessing import build_preprocessor, load_prepared_splits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "dimensionality"
VARIANCE_THRESHOLD = 0.95  # same value used by build_pipeline(reduction="PCA")


def explained_variance(X_train):
    """Fit preprocessing + full PCA on training rows and save the variance profile."""
    X_proc = build_preprocessor().fit_transform(X_train)
    pca = PCA(svd_solver="full").fit(X_proc)

    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    n_keep = int(np.searchsorted(cumulative, VARIANCE_THRESHOLD) + 1)

    table = pd.DataFrame({
        "Component": np.arange(1, len(ratio) + 1),
        "Explained_Variance_Ratio": ratio,
        "Cumulative_Explained_Variance": cumulative,
    })
    table.to_csv(OUT / "classification_pca_explained_variance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    shown = min(len(ratio), 40)
    axes[0].bar(np.arange(1, shown + 1), ratio[:shown], color="#4C72B0")
    axes[0].set(title="Scree plot (first 40 components)", xlabel="Component",
                ylabel="Explained variance ratio")
    axes[1].plot(np.arange(1, len(ratio) + 1), cumulative, color="#4C72B0")
    axes[1].axhline(VARIANCE_THRESHOLD, ls="--", color="#C44E52",
                    label=f"{VARIANCE_THRESHOLD:.0%} threshold")
    axes[1].axvline(n_keep, ls=":", color="gray", label=f"{n_keep} components")
    axes[1].set(title="Cumulative explained variance", xlabel="Components",
                ylabel="Cumulative ratio")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "classification_pca_variance.png", dpi=130)
    plt.close(fig)

    print(f"Processed features: {X_proc.shape[1]}")
    print(f"Components retained for {VARIANCE_THRESHOLD:.0%} variance: {n_keep}")
    return X_proc.shape[1], n_keep


def compare_with_without_pca(bundle):
    """Train Logistic Regression and Decision Tree with and without PCA (validation metrics)."""
    rows = []
    for model_name, factory in [("logistic", create_logistic), ("decision_tree", create_tree)]:
        for reduction in ["original", "PCA"]:
            pipe = build_pipeline(factory(), reduction=reduction)
            start = time.perf_counter()
            pipe.fit(bundle["X_train"], bundle["y_train"])
            seconds = time.perf_counter() - start
            metrics = evaluate_classifier(pipe, bundle["X_val"], bundle["y_val"])
            dims = (
                int(pipe.named_steps["reduce"].n_components_)
                if reduction == "PCA"
                else int(pipe.named_steps["preprocess"].transform(bundle["X_train"].head(1)).shape[1])
            )
            rows.append({
                "model": model_name,
                "representation": reduction,
                "input_dimensions": dims,
                "train_seconds": seconds,
                **{f"val_{k}": v for k, v in metrics.items()},
            })
            print(f"{model_name:14s} {reduction:9s} dims={dims:3d} "
                  f"F1={metrics['f1']:.4f} ROC-AUC={metrics['roc_auc']:.4f}")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "classification_pca_comparison.csv", index=False)
    return table


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_prepared_splits(save_split=False)
    n_features, n_keep = explained_variance(bundle["X_train"])
    pd.DataFrame([{
        "processed_features": n_features,
        "variance_threshold": VARIANCE_THRESHOLD,
        "components_retained": n_keep,
        "fitted_on": "classification training split only",
    }]).to_csv(OUT / "classification_pca_summary.csv", index=False)
    compare_with_without_pca(bundle)
    print(f"Saved results in: {OUT}")


if __name__ == "__main__":
    main()
