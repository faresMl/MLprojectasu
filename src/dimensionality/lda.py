# ============================================================
# LDA - ORIGINAL vs PCA vs LDA FEATURES FOR A CLASSIFIER
# ============================================================
#
# Compares three feature representations for the cancellation classifier
# (Logistic Regression baseline estimator), using the team's
# src.classification.evaluation.build_pipeline:
#   original : preprocessing only
#   PCA      : preprocessing -> PCA(95% variance)
#   LDA      : preprocessing -> LDA(1 component; binary target => max 1)
# Every transformation is fitted inside the pipeline on the TRAINING split
# only and evaluated on the VALIDATION split (test split untouched).
#
# Run:  python -m src.dimensionality.lda

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.classification.baseline.model_a import create_model as create_logistic
from src.classification.evaluation import build_pipeline, evaluate_classifier
from src.classification.preprocessing import load_prepared_splits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "dimensionality"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = load_prepared_splits(save_split=False)

    rows, fitted = [], {}
    for reduction in ["original", "PCA", "LDA"]:
        pipe = build_pipeline(create_logistic(), reduction=reduction)
        start = time.perf_counter()
        pipe.fit(bundle["X_train"], bundle["y_train"])
        seconds = time.perf_counter() - start
        metrics = evaluate_classifier(pipe, bundle["X_val"], bundle["y_val"])
        if reduction == "PCA":
            dims = int(pipe.named_steps["reduce"].n_components_)
        elif reduction == "LDA":
            dims = 1
        else:
            dims = int(pipe.named_steps["preprocess"].transform(bundle["X_train"].head(1)).shape[1])
        fitted[reduction] = pipe
        rows.append({
            "model": "logistic",
            "representation": reduction,
            "input_dimensions": dims,
            "train_seconds": seconds,
            **{f"val_{k}": v for k, v in metrics.items()},
        })
        print(f"logistic {reduction:9s} dims={dims:3d} F1={metrics['f1']:.4f} "
              f"ROC-AUC={metrics['roc_auc']:.4f} Acc={metrics['accuracy']:.4f}")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "classification_original_pca_lda.csv", index=False)

    # LDA projection of validation bookings, coloured by the true label.
    lda_pipe = fitted["LDA"]
    reduced = lda_pipe[:-1].transform(bundle["X_val"])[:, 0]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    y_val = bundle["y_val"].to_numpy()
    ax.hist(reduced[y_val == 0], bins=60, alpha=0.6, label="Not canceled (0)", color="#4C72B0")
    ax.hist(reduced[y_val == 1], bins=60, alpha=0.6, label="Canceled (1)", color="#C44E52")
    ax.set(title="LDA component (validation bookings)", xlabel="LD1", ylabel="Bookings")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "classification_lda_projection.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(table["representation"], table["val_f1"], color=["#4C72B0", "#55A868", "#C44E52"])
    for i, v in enumerate(table["val_f1"]):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center")
    ax.set(title="Logistic Regression - validation F1 by representation", ylabel="F1",
           ylim=(0, max(table["val_f1"]) * 1.15))
    fig.tight_layout()
    fig.savefig(OUT / "classification_original_pca_lda_f1.png", dpi=130)
    plt.close(fig)
    print(f"Saved results in: {OUT}")


if __name__ == "__main__":
    main()
