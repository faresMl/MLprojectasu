
"""CSE382 H2 | First K-Means clustering baseline (k=3).

Use the saved seven-feature, 50/50 weighted matrices.
Fit the model ONLY on chronological training bookings.
Evaluate on training and validation; never load test observations.

Run from the project root:
    python clustering_kmeans_baseline.py
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)


# ==========================================
# 1. FILE PATHS AND MODEL SETTINGS
# ==========================================

INPUT_FILE = Path(
    "outputs/clustering_preprocessing/core_7features_50_50.npz"
)

OUTPUT_DIR = Path("outputs/clustering_kmeans/baseline_k3")

K = 3
RANDOM_STATE = 42
SILHOUETTE_SAMPLE = 2000


# ==========================================
# 2. LOAD THE PREPROCESSED DATA
# ==========================================

def load_data():
    """Load only training and validation data."""

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. "
            "Run clustering_preprocessing.py first."
        )

    with np.load(INPUT_FILE, allow_pickle=False) as saved:

        required = {
            "X_train",
            "X_validation",
            "train_row_ids",
            "validation_row_ids"
        }

        if not required.issubset(saved.files):
            raise ValueError(
                "Preprocessing archive lacks required arrays."
            )

        x_train = saved["X_train"]
        x_validation = saved["X_validation"]

        train_ids = saved["train_row_ids"]
        validation_ids = saved["validation_row_ids"]

    # Validate the matrices and source-row IDs
    for name, matrix, row_ids in [
        ("training", x_train, train_ids),
        ("validation", x_validation, validation_ids)
    ]:

        if matrix.ndim != 2 or len(matrix) < K:
            raise ValueError(
                f"Invalid {name} matrix dimensions."
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{name.title()} matrix contains NaN or infinity."
            )

        if (
            len(row_ids) != len(matrix)
            or len(np.unique(row_ids)) != len(row_ids)
        ):
            raise ValueError(
                f"Invalid {name} source-row identifiers."
            )

    if x_train.shape[1] != x_validation.shape[1]:
        raise ValueError(
            "Train and validation feature counts differ."
        )

    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError(
            "Train and validation row identifiers overlap."
        )

    return x_train, x_validation, train_ids, validation_ids


# ==========================================
# 3. CLUSTERING EVALUATION METRICS
# ==========================================

def evaluate(matrix, labels):
    """Evaluate clustering without fitting a new model."""

    n_clusters = len(np.unique(labels))

    if not 2 <= n_clusters < len(matrix):
        raise ValueError(
            "Metrics require at least two nonempty clusters."
        )

    silhouette = silhouette_score(
        matrix,
        labels,
        sample_size=min(SILHOUETTE_SAMPLE, len(matrix)),
        random_state=RANDOM_STATE
    )

    davies_bouldin = davies_bouldin_score(
        matrix,
        labels
    )

    calinski_harabasz = calinski_harabasz_score(
        matrix,
        labels
    )

    return {
        "silhouette_sampled": float(silhouette),
        "davies_bouldin": float(davies_bouldin),
        "calinski_harabasz": float(calinski_harabasz)
    }


# ==========================================
# 4. SAVE CLUSTER ASSIGNMENTS
# ==========================================

def save_assignments(path, row_ids, labels):
    """Save each booking's original row ID and cluster."""

    assignments = pd.DataFrame({
        "source_row": row_ids,
        "cluster": labels
    })

    assignments.to_csv(path, index=False)


# ==========================================
# 5. TRAIN THE K-MEANS MODEL
# ==========================================

def main():

    # Load data
    x_train, x_val, train_ids, val_ids = load_data()

    # Initialize the baseline K-Means model
    model = KMeans(
        n_clusters=K,
        init="k-means++",
        n_init=10,
        max_iter=300,
        random_state=RANDOM_STATE
    )

    # Fit ONLY on training data
    start = perf_counter()

    train_labels = model.fit_predict(x_train)

    fit_seconds = perf_counter() - start

    # Predict validation labels without refitting
    val_labels = model.predict(x_val)


    # ======================================
    # 6. EVALUATE THE MODEL
    # ======================================

    evaluation_start = perf_counter()

    train_scores = evaluate(
        x_train,
        train_labels
    )

    val_scores = evaluate(
        x_val,
        val_labels
    )

    evaluation_seconds = (
        perf_counter() - evaluation_start
    )

    # Training inertia
    train_inertia = float(model.inertia_)

    train_mean_sq_dist = (
        train_inertia / len(x_train)
    )

    # Validation distances to fixed centroids
    val_distances = model.transform(x_val)

    val_mean_sq_dist = float(
        np.mean(
            np.min(val_distances ** 2, axis=1)
        )
    )


    # ======================================
    # 7. CALCULATE CLUSTER SIZES
    # ======================================

    train_sizes = np.bincount(
        train_labels,
        minlength=K
    )

    val_sizes = np.bincount(
        val_labels,
        minlength=K
    )


    # ======================================
    # 8. CREATE EVALUATION REPORT
    # ======================================

    report = {
        "model": "KMeans",
        "stage": "untuned_baseline",

        "parameters": {
            "k": K,
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300,
            "random_state": RANDOM_STATE
        },

        "features": int(x_train.shape[1]),
        "n_train": int(len(x_train)),
        "n_validation": int(len(x_val)),

        "n_iterations": int(model.n_iter_),

        "fit_seconds": float(fit_seconds),

        "evaluation_seconds": float(
            evaluation_seconds
        ),

        "silhouette_sample_size": SILHOUETTE_SAMPLE,

        "train_inertia": train_inertia,

        "train_mean_squared_centroid_distance": (
            train_mean_sq_dist
        ),

        "validation_mean_squared_centroid_distance": (
            val_mean_sq_dist
        ),

        "train": {
            **train_scores,
            "cluster_sizes": train_sizes.tolist()
        },

        "validation": {
            **val_scores,
            "cluster_sizes": val_sizes.tolist()
        },

        "test_used": False
    }


    # ======================================
    # 9. SAVE THE MODEL AND RESULTS
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save trained K-Means
    joblib.dump(
        model,
        OUTPUT_DIR / "kmeans_k3.joblib"
    )

    # Save cluster assignments
    save_assignments(
        OUTPUT_DIR / "train_assignments.csv",
        train_ids,
        train_labels
    )

    save_assignments(
        OUTPUT_DIR / "validation_assignments.csv",
        val_ids,
        val_labels
    )

    # Save cluster sizes
    sizes = pd.DataFrame({
        "cluster": np.arange(K),

        "train_count": train_sizes,

        "train_percent": (
            100 * train_sizes / len(x_train)
        ),

        "validation_count": val_sizes,

        "validation_percent": (
            100 * val_sizes / len(x_val)
        )
    })

    sizes.to_csv(
        OUTPUT_DIR / "cluster_sizes.csv",
        index=False
    )

    # Save evaluation metrics
    metrics_path = (
        OUTPUT_DIR / "baseline_metrics.json"
    )

    metrics_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )


    # ======================================
    # 10. PRINT THE RESULTS
    # ======================================

    print("\nCSE382: K-Means baseline (k=3)")

    print(
        f"Training: {x_train.shape}; "
        f"validation: {x_val.shape}"
    )

    print("Test partition: not loaded")

    print(
        f"Iterations: {model.n_iter_}; "
        f"fitting time: {fit_seconds:.3f} s"
    )

    print(
        f"Evaluation time: "
        f"{evaluation_seconds:.3f} s"
    )

    print(
        f"Training inertia: "
        f"{train_inertia:.3f}"
    )

    print(
        f"Training mean squared centroid distance: "
        f"{train_mean_sq_dist:.4f}"
    )

    print(
        f"Validation mean squared centroid distance: "
        f"{val_mean_sq_dist:.4f}"
    )

    for name, scores in [
        ("Training", train_scores),
        ("Validation", val_scores)
    ]:

        print(f"\n{name} scores:")

        print(
            "  Silhouette (sampled): "
            f"{scores['silhouette_sampled']:.4f}"
        )

        print(
            "  Davies-Bouldin: "
            f"{scores['davies_bouldin']:.4f}"
        )

        print(
            "  Calinski-Harabasz: "
            f"{scores['calinski_harabasz']:.2f}"
        )

    print("\nCluster sizes:")

    print(
        sizes.to_string(index=False)
    )

    print(
        f"\nSaved results in: "
        f"{OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
