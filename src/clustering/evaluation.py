"""Clustering - unified evaluation of all saved models (baseline vs tuned).

Each algorithm script (baseline/model_a..c, tuned/model_a..c_tuned) already
reports its own numbers.  This module puts the SIX saved models
(K-Means, GMM, DBSCAN x baseline/tuned) side by side with ONE protocol, so
the comparison across algorithms is fair:

    * same preprocessed matrices (src/clustering/preprocessing.py: scaler,
      one-hot encoder and ADR cap fitted on the training split only)
    * labels for unseen bookings: K-Means / GMM ``predict``; DBSCAN uses the
      team's nearest-core rule ``predict_dbscan`` (noise = -1)
    * metrics computed with the team's ``evaluate`` function (model_c.py):
        Clusters, Noise %, Smallest cluster %,
        Silhouette (higher = better), Davies-Bouldin (lower = better),
        Silhouette with noise kept as one group (fair for DBSCAN)
      plus Calinski-Harabasz (higher = better)
    * VALIDATION split = where hyperparameters were chosen,
      TEST split       = unseen confirmation only (nothing is re-tuned).

Leakage note: IsCanceled / ReservationStatus are never inputs and are never
used to pick hyperparameters.  The cancellation rate per cluster is computed
AFTER clustering, only to help interpret the segments.

Outputs (outputs/clustering/):
    clustering_evaluation_summary.csv    6 models x (validation, test) metrics
    clustering_baseline_vs_tuned.csv     change from tuning per algorithm
    clustering_cluster_interpretation.csv  size / mean features / cancel rate per cluster (tuned)
    clustering_evaluation_metrics.png    Silhouette / DBI / CH bars
    clustering_tuned_test_pca.png        2-D PCA view of the 3 tuned models

Run:  python -m src.clustering.evaluation
"""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import calinski_harabasz_score  # noqa: E402

from src.clustering.baseline.model_c import evaluate, load_preprocessing, predict_dbscan  # noqa: E402

ALGORITHMS = {"kmeans": "K-Means", "gmm": "GMM", "dbscan": "DBSCAN"}
VERSIONS = ("baseline", "tuned")
SEED = 42


def predict(name, model, X):
    """Cluster labels for unseen rows without refitting."""
    return predict_dbscan(model, X) if name == "dbscan" else model.predict(X)


def calinski(X, labels):
    mask = labels != -1  # noise is not a cluster
    return calinski_harabasz_score(X[mask], labels[mask]) if len(np.unique(labels[mask])) >= 2 else np.nan


def split_index(out_dir, split):
    """Original row ids of a split, in the same order as preprocessing.py uses."""
    table = pd.read_csv(out_dir / "data_split.csv", index_col="RowID")["Split"]
    return table[table == split].index


def main():
    P = load_preprocessing()
    root, out = P["ROOT"], P["OUT"]
    X = {"Validation": P["X_val"], "Test": P["X_test"]}

    rows, labels_of = [], {}
    for name, label in ALGORITHMS.items():
        for version in VERSIONS:
            path = root / "artifacts" / f"{name}_{version}.joblib"
            if not path.exists():
                print(f"missing {path.name} - run the {label} {version} script first")
                continue
            model = joblib.load(path)["model"]
            row = {"Algorithm": label, "Version": version.capitalize()}
            for split, matrix in X.items():
                lab = predict(name, model, matrix)
                labels_of[(name, version, split)] = lab
                row.update(evaluate(matrix, lab, split))
                row[f"{split}_Calinski_Harabasz"] = calinski(matrix, lab)
            rows.append(row)
            print(f"{label:8s} {version:8s} val silhouette={row['Validation_Silhouette']:.4f} "
                  f"DBI={row['Validation_DBI']:.3f} clusters={row['Validation_Clusters']}")

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "clustering_evaluation_summary.csv", index=False)

    # Baseline -> tuned change per algorithm (validation split).
    changes = []
    for label in ALGORITHMS.values():
        part = summary[summary["Algorithm"].eq(label)].set_index("Version")
        if {"Baseline", "Tuned"} <= set(part.index):
            b, t = part.loc["Baseline"], part.loc["Tuned"]
            changes.append({
                "Algorithm": label,
                "Baseline_Clusters": b["Validation_Clusters"], "Tuned_Clusters": t["Validation_Clusters"],
                "Baseline_Silhouette": b["Validation_Silhouette"], "Tuned_Silhouette": t["Validation_Silhouette"],
                "Silhouette_Change": t["Validation_Silhouette"] - b["Validation_Silhouette"],
                "Baseline_DBI": b["Validation_DBI"], "Tuned_DBI": t["Validation_DBI"],
                "DBI_Change": t["Validation_DBI"] - b["Validation_DBI"],
                "Tuned_Noise_pct": t["Validation_Noise_pct"],
            })
    pd.DataFrame(changes).to_csv(out / "clustering_baseline_vs_tuned.csv", index=False)

    # Interpretation of the tuned segments on the validation split (post-hoc only).
    df = P["df"]
    val_rows = df.loc[split_index(out, "validation")]
    num = [c for c in P["num"] if c in val_rows.columns]
    interp = []
    for name, label in ALGORITHMS.items():
        lab = labels_of.get((name, "tuned", "Validation"))
        if lab is None:
            continue
        frame = val_rows.assign(Cluster=lab)
        for cluster, group in frame.groupby("Cluster"):
            interp.append({
                "Algorithm": label, "Cluster": "noise" if cluster == -1 else int(cluster),
                "Bookings": len(group), "Share_pct": 100 * len(group) / len(frame),
                **{f"Mean_{c}": group[c].mean() for c in num},
                "Top_MarketSegment": group["MarketSegment"].mode().iloc[0],
                "Top_CustomerType": group["CustomerType"].mode().iloc[0],
                "Cancel_Rate_pct_(post-hoc)": 100 * group["IsCanceled"].mean(),
            })
    pd.DataFrame(interp).to_csv(out / "clustering_cluster_interpretation.csv", index=False)

    # Figure 1: metric bars.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (metric, title) in zip(axes, [("Validation_Silhouette", "Silhouette (higher better)"),
                                          ("Validation_DBI", "Davies-Bouldin (lower better)"),
                                          ("Validation_Calinski_Harabasz", "Calinski-Harabasz (higher better)")]):
        pivot = summary.pivot(index="Algorithm", columns="Version", values=metric)
        pivot.plot.bar(ax=ax, color=["#9db5e8", "#3a6fd8"], rot=0)
        ax.set_title(title)
        ax.set_xlabel("")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f" if "Calinski" not in metric else "%.0f", fontsize=8)
    fig.suptitle("Clustering - baseline vs tuned (validation split)")
    fig.tight_layout()
    fig.savefig(out / "clustering_evaluation_metrics.png", dpi=150)
    plt.close(fig)

    # Figure 2: PCA (fitted on training data) view of the tuned models on the test split.
    pca = PCA(n_components=2, random_state=SEED).fit(P["X_train"])
    Z = pca.transform(X["Test"])
    rng = np.random.default_rng(SEED)
    show = rng.choice(len(Z), size=min(6000, len(Z)), replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (name, label) in zip(axes, ALGORITHMS.items()):
        lab = labels_of.get((name, "tuned", "Test"))
        if lab is None:
            continue
        ax.scatter(Z[show, 0], Z[show, 1], c=lab[show], cmap="tab10", s=4, alpha=0.6)
        ax.set_title(f"{label} tuned - {len(set(lab) - {-1})} clusters")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle(f"Test bookings in PCA space ({pca.explained_variance_ratio_.sum():.0%} variance shown)")
    fig.tight_layout()
    fig.savefig(out / "clustering_tuned_test_pca.png", dpi=150)
    plt.close(fig)

    cols = ["Algorithm", "Version", "Validation_Clusters", "Validation_Silhouette", "Validation_DBI",
            "Validation_Calinski_Harabasz", "Test_Silhouette", "Test_DBI"]
    print("\n" + summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
