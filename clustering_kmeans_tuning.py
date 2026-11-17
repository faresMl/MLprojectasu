
"""CSE382 H2 — K-Means k-search (k=2..10) with fixed preprocessing.

Run from the MLprojectasu project root:
    python clustering_kmeans_tuning.py

Uses ONLY the saved chronological training and validation matrices.
Never loads X_test. The existing k=3 baseline is not overwritten.

Outputs: CSV/JSON metric tables, cluster-size table, saved models,
fixed silhouette sampling indices, and metric-versus-k charts.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


# ==========================================
# 1. EXPERIMENT CONFIGURATION
# ==========================================

INPUT_FILE = Path(
    "outputs/clustering_preprocessing/core_7features_50_50.npz"
)

OUTPUT_DIR = Path("outputs/clustering_kmeans/k_search")

K_VALUES = range(2, 11)

STABILITY_SEEDS = (42, 7, 21)

RANDOM_STATE = 42
N_INIT = 10
MAX_ITER = 300

SILHOUETTE_SAMPLE_SIZE = 2000


# ==========================================
# 2. LOAD TRAINING AND VALIDATION DATA
# ==========================================

def load_train_validation():
    """Load preprocessed training and validation data only."""

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Missing {INPUT_FILE}. "
            "Run clustering_preprocessing.py first."
        )

    with np.load(INPUT_FILE, allow_pickle=False) as archive:

        required = {
            "X_train",
            "X_validation",
            "train_row_ids",
            "validation_row_ids"
        }

        if not required.issubset(archive.files):
            raise ValueError(
                "Preprocessing file is missing required arrays."
            )

        x_train = np.asarray(
            archive["X_train"],
            dtype=np.float64
        )

        x_validation = np.asarray(
            archive["X_validation"],
            dtype=np.float64
        )

        train_ids = archive["train_row_ids"]
        validation_ids = archive["validation_row_ids"]

    for name, matrix, ids in (
        ("training", x_train, train_ids),
        ("validation", x_validation, validation_ids),
    ):

        if matrix.ndim != 2 or matrix.shape[0] < max(K_VALUES):
            raise ValueError(
                f"Invalid {name} matrix shape: {matrix.shape}"
            )

        if len(ids) != len(matrix):
            raise ValueError(
                f"Invalid source-row IDs in {name} matrix."
            )

        if len(np.unique(ids)) != len(ids):
            raise ValueError(
                f"Duplicate source-row IDs in {name} matrix."
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{name.title()} matrix contains NaN/infinity."
            )

    if x_train.shape[1] != x_validation.shape[1]:
        raise ValueError(
            "Train and validation widths must match."
        )

    if np.intersect1d(train_ids, validation_ids).size > 0:
        raise ValueError(
            "Training and validation row IDs overlap."
        )

    return x_train, x_validation, train_ids, validation_ids


# ==========================================
# 3. FIXED SILHOUETTE SAMPLE
# ==========================================

def fixed_sample_indices(n_rows):
    """Choose the same sampled rows for every value of k."""

    rng = np.random.RandomState(RANDOM_STATE)

    return rng.permutation(n_rows)[
        :min(SILHOUETTE_SAMPLE_SIZE, n_rows)
    ]


# ==========================================
# 4. EVALUATION METRICS
# ==========================================

def evaluate_partition(matrix, labels, sampled_indices):
    """Evaluate clustering without fitting a new model."""

    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= len(matrix):
        raise ValueError(
            "Metrics require at least 2 nonempty clusters."
        )

    sampled_labels = labels[sampled_indices]

    if len(np.unique(sampled_labels)) < 2:
        silhouette = float("nan")
    else:
        silhouette = float(
            silhouette_score(
                matrix[sampled_indices],
                sampled_labels
            )
        )

    return {
        "silhouette": silhouette,

        "davies_bouldin": float(
            davies_bouldin_score(matrix, labels)
        ),

        "calinski_harabasz": float(
            calinski_harabasz_score(matrix, labels)
        ),
    }


# ==========================================
# 5. BUILD K-MEANS MODEL
# ==========================================

def make_model(k, seed):
    """Build a consistent K-Means model."""

    return KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=seed
    )


# ==========================================
# 6. CHECK CLUSTER STABILITY
# ==========================================

def stability_on_validation(
    k,
    x_train,
    x_validation,
    first_model
):
    """Compare cluster assignments across random seeds."""

    predictions = [
        first_model.predict(x_validation)
    ]

    for seed in STABILITY_SEEDS:

        if seed == RANDOM_STATE:
            continue

        alternative_model = make_model(k, seed)

        # Fit on training data only
        alternative_model.fit(x_train)

        # Predict the same validation bookings
        predictions.append(
            alternative_model.predict(x_validation)
        )

    pairwise_ari = [
        adjusted_rand_score(
            predictions[i],
            predictions[j]
        )

        for i in range(len(predictions))
        for j in range(i + 1, len(predictions))
    ]

    if not pairwise_ari:
        return float("nan")

    return float(np.mean(pairwise_ari))


# ==========================================
# 7. GENERATE EVALUATION PLOTS
# ==========================================

def save_plots(results):
    """Save metric-versus-k plots."""

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    except ImportError:
        print(
            "Matplotlib not installed: "
            "charts skipped; CSV and models saved."
        )
        print(
            "To enable charts: "
            "python -m pip install matplotlib"
        )
        return

    chart_definitions = [
        (
            "train_inertia",
            "Training inertia",
            "inertia_elbow.png"
        ),
        (
            "validation_silhouette",
            "Validation silhouette (fixed 2,000 rows)",
            "validation_silhouette.png"
        ),
        (
            "validation_davies_bouldin",
            "Validation Davies-Bouldin (lower is better)",
            "validation_davies_bouldin.png"
        ),
        (
            "validation_calinski_harabasz",
            "Validation Calinski-Harabasz",
            "validation_calinski_harabasz.png"
        ),
        (
            "stability_ari",
            "Seed stability (mean pairwise ARI on validation)",
            "seed_stability_ari.png"
        ),
        (
            "min_validation_cluster_percent",
            "Smallest validation cluster (%)",
            "smallest_cluster_percent.png"
        ),
    ]

    for column, title, filename in chart_definitions:

        fig, ax = plt.subplots(figsize=(7.5, 4.3))

        ax.plot(
            results["k"],
            results[column],
            marker="o",
            linewidth=1.8
        )

        ax.set_xticks(list(K_VALUES))
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel(column.replace("_", " ").title())
        ax.set_title(title)
        ax.grid(alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / filename,
            dpi=160
        )

        plt.close(fig)


# ==========================================
# 8. RUN K-MEANS TUNING
# ==========================================

def main():

    x_train, x_validation, train_ids, validation_ids = (
        load_train_validation()
    )

    train_sample = fixed_sample_indices(len(x_train))

    validation_sample = fixed_sample_indices(
        len(x_validation)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    models_dir = OUTPUT_DIR / "models"

    models_dir.mkdir(exist_ok=True)

    # Save sampling choices for reproducibility
    np.savez_compressed(
        OUTPUT_DIR / "fixed_silhouette_samples.npz",
        train_row_ids=train_ids[train_sample],
        validation_row_ids=validation_ids[validation_sample],
    )

    results = []
    size_rows = []

    print("\nCSE382: K-Means k-search (2..10)")

    print(
        f"Training: {x_train.shape} | "
        f"Validation: {x_validation.shape}"
    )

    print(
        "Representation: seven features, "
        "50/50 blocks (fixed)"
    )

    print("Test partition: NOT loaded")

    # Train one model for every value of k
    for k in K_VALUES:

        model = make_model(k, RANDOM_STATE)

        # Fit only on training data
        start = perf_counter()

        train_labels = model.fit_predict(x_train)

        fit_seconds = perf_counter() - start

        # Validation prediction without refitting
        validation_labels = model.predict(x_validation)

        # Evaluate model
        eval_start = perf_counter()

        train_scores = evaluate_partition(
            x_train,
            train_labels,
            train_sample
        )

        validation_scores = evaluate_partition(
            x_validation,
            validation_labels,
            validation_sample
        )

        mean_stability_ari = stability_on_validation(
            k,
            x_train,
            x_validation,
            model
        )

        evaluation_seconds = (
            perf_counter() - eval_start
        )

        # Calculate cluster sizes
        train_sizes = np.bincount(
            train_labels,
            minlength=k
        )

        validation_sizes = np.bincount(
            validation_labels,
            minlength=k
        )

        # Validation distances to fixed centroids
        validation_min_sq_dist = np.min(
            model.transform(x_validation) ** 2,
            axis=1
        ).mean()

        # Save evaluation results
        results.append({
            "k": k,

            "train_inertia": float(model.inertia_),

            "train_mean_squared_centroid_distance": float(
                model.inertia_ / len(x_train)
            ),

            "validation_mean_squared_centroid_distance": float(
                validation_min_sq_dist
            ),

            "train_silhouette": train_scores["silhouette"],

            "validation_silhouette": validation_scores["silhouette"],

            "train_davies_bouldin": train_scores["davies_bouldin"],

            "validation_davies_bouldin": validation_scores["davies_bouldin"],

            "train_calinski_harabasz": train_scores["calinski_harabasz"],

            "validation_calinski_harabasz": validation_scores["calinski_harabasz"],

            "stability_ari": mean_stability_ari,

            "min_train_cluster_percent": float(
                100 * train_sizes.min() / len(x_train)
            ),

            "min_validation_cluster_percent": float(
                100 * validation_sizes.min() / len(x_validation)
            ),

            "empty_validation_clusters": int(
                np.count_nonzero(validation_sizes == 0)
            ),

            "n_iterations": int(model.n_iter_),

            "fit_seconds": float(fit_seconds),

            "evaluation_seconds": float(evaluation_seconds),
        })

        # Save the size of every cluster
        for cluster in range(k):

            size_rows.append({
                "k": k,
                "cluster": cluster,

                "train_count": int(train_sizes[cluster]),

                "train_percent": float(
                    100 * train_sizes[cluster] / len(x_train)
                ),

                "validation_count": int(
                    validation_sizes[cluster]
                ),

                "validation_percent": float(
                    100 * validation_sizes[cluster]
                    / len(x_validation)
                ),
            })

        # Save each trained model
        joblib.dump(
            model,
            models_dir / f"kmeans_k{k}.joblib"
        )

        print(
            f"k={k:2d}  "
            f"val silhouette={validation_scores['silhouette']:.4f} "
            f"DB={validation_scores['davies_bouldin']:.4f} "
            f"ARI={mean_stability_ari:.3f} "
            f"min val cluster="
            f"{100 * validation_sizes.min() / len(x_validation):.2f}% "
            f"fit={fit_seconds:.2f}s"
        )

    # ==========================================
    # 9. SAVE RESULTS
    # ==========================================

    table = pd.DataFrame(results)

    table.to_csv(
        OUTPUT_DIR / "kmeans_k_comparison.csv",
        index=False
    )

    pd.DataFrame(size_rows).to_csv(
        OUTPUT_DIR / "kmeans_cluster_sizes_by_k.csv",
        index=False
    )

    metadata = {
        "description": (
            "K-Means k search; final k is NOT selected automatically"
        ),

        "k_values": list(K_VALUES),

        "training_rows": len(x_train),
        "validation_rows": len(x_validation),

        "input_features": x_train.shape[1],

        "source": str(INPUT_FILE),

        "representation": (
            "seven core source features; 50/50 weighted blocks"
        ),

        "initialization": "k-means++",
        "n_init": N_INIT,
        "max_iter": MAX_ITER,

        "main_random_state": RANDOM_STATE,
        "stability_seeds": list(STABILITY_SEEDS),

        "silhouette_sample_size": SILHOUETTE_SAMPLE_SIZE,

        "silhouette_sampling": (
            "fixed random sample for each partition across all k"
        ),

        "test_used": False,

        "warning": (
            "Compare scores only within the same fixed representation. "
            "Review stability, sizes, and interpretability before choosing k."
        ),
    }

    (
        OUTPUT_DIR / "k_search_protocol.json"
    ).write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    # Generate plots
    save_plots(table)

    # Show the strongest metrics, without
    # automatically selecting the final k
    valid_sil = table.dropna(
        subset=["validation_silhouette"]
    )

    if not valid_sil.empty:

        highest_silhouette_k = int(
            valid_sil.loc[
                valid_sil["validation_silhouette"].idxmax(),
                "k"
            ]
        )

        print(
            f"\nHighest validation silhouette: "
            f"k={highest_silhouette_k}"
        )

    lowest_db_k = int(
        table.loc[
            table["validation_davies_bouldin"].idxmin(),
            "k"
        ]
    )

    print(
        f"Lowest validation Davies-Bouldin: k={lowest_db_k}"
    )

    print("These may disagree. No final k has been chosen.")

    print(
        f"Comparison saved in: {OUTPUT_DIR.resolve()}"
    )


if __name__ == "__main__":
    main()
