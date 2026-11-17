"""CSE382 H2 — K-Means sensitivity tests for Children and duplicate profiles.

Run from the MLprojectasu project root:
    python clustering_kmeans_sensitivity.py

Compares k=4 and k=6 using TRAIN + VALIDATION only:
    1. Original baseline (saved model, no refitting).
    2. Replace Children with a binary HasChildren indicator.
    3. Fit on unique seven-feature training profiles (baseline representation).

All comparisons use the same validation bookings. The fixed-reference
Silhouette scores are measured in the ORIGINAL baseline feature space;
interpret them alongside stability, sizes, and original-unit profiles.
The test matrix and outcome fields are never selected or scored.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from common_preprocessing import prepare_common_data
from clustering_preprocessing import clean_inputs, LOG_NUMERIC, CATEGORICAL


DATA_FILE = Path("data/raw/H2.csv")
SPLIT_FILE = Path("outputs/clustering/split_indices_FINAL.csv")
BASELINE_MATRIX_FILE = Path("outputs/clustering_preprocessing/core_7features_50_50.npz")
BASELINE_MODELS = Path("outputs/clustering_kmeans/k_search/models")
OUTPUT_DIR = Path("outputs/clustering_kmeans/sensitivity")

K_VALUES = (4, 6)
SEEDS = (42, 7, 21)
RANDOM_STATE = 42
SILHOUETTE_SAMPLE = 2000
NUMERIC_SHARE = 0.50


# 1. Load only source features and the PREVIOUSLY SAVED train/validation rows.
def load_data():
    data, _ = prepare_common_data(DATA_FILE)
    with np.load(BASELINE_MATRIX_FILE, allow_pickle=False) as arrays:
        required = {"X_train", "X_validation", "train_row_ids", "validation_row_ids"}
        if not required.issubset(arrays.files):
            raise ValueError("Baseline preprocessing archive is missing arrays.")
        x_train = np.asarray(arrays["X_train"], dtype=float)
        x_val = np.asarray(arrays["X_validation"], dtype=float)
        train_ids = arrays["train_row_ids"]
        val_ids = arrays["validation_row_ids"]

    split = pd.read_csv(SPLIT_FILE).set_index("source_row")
    if not split.index.is_unique:
        raise ValueError("The saved split contains duplicate row IDs.")

    for name, matrix, ids in (("train", x_train, train_ids), ("validation", x_val, val_ids)):
        if len(matrix) != len(ids) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Invalid {name} matrix IDs.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {name} matrix values.")
        if not split.loc[ids, "split"].eq(name).all():
            raise ValueError(f"{name} source IDs do not match the saved split.")

    if np.intersect1d(train_ids, val_ids).size or x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Train and validation rows or columns overlap incorrectly.")

    # Do not retain the other 24 source variables (including IsCanceled).
    seven = list(LOG_NUMERIC) + ["Adults", "Children"] + list(CATEGORICAL)
    train = clean_inputs(data.loc[train_ids, seven])
    val = clean_inputs(data.loc[val_ids, seven])
    return x_train, x_val, train, val


# 2. Alternative: replace the numeric count Children with numeric HasChildren.
def to_binary_children(frame):
    result = frame.copy()
    children = result["Children"]
    # Missing values stay missing until the training-fitted median imputer.
    result["HasChildren"] = np.where(
        children.isna(), np.nan, children.gt(0).astype(float)
    )
    return result.drop(columns="Children")


def binary_children_matrices(train, val):
    numeric_counts = ["Adults", "HasChildren"]
    transformer = ColumnTransformer([
        ("log", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]), list(LOG_NUMERIC)),
        ("counts", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric_counts),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CATEGORICAL)),
    ], sparse_threshold=0)

    # The ONLY fit operation below uses training data.
    raw_train = np.asarray(transformer.fit_transform(to_binary_children(train)), dtype=float)
    raw_val = np.asarray(transformer.transform(to_binary_children(val)), dtype=float)

    numeric_count = len(LOG_NUMERIC) + len(numeric_counts)
    num_dist = 2.0 * np.var(raw_train[:, :numeric_count], axis=0).sum()
    cat_dist = 2.0 * np.var(raw_train[:, numeric_count:], axis=0).sum()
    if min(num_dist, cat_dist) <= 0:
        raise ValueError("Zero-variance numerical or categorical block.")

    numeric_weight = float(np.sqrt(NUMERIC_SHARE / num_dist))
    categorical_weight = float(np.sqrt((1 - NUMERIC_SHARE) / cat_dist))

    def apply_weights(matrix):
        weighted = np.asarray(matrix, dtype=float).copy()
        weighted[:, :numeric_count] *= numeric_weight
        weighted[:, numeric_count:] *= categorical_weight
        if not np.isfinite(weighted).all():
            raise ValueError("Non-finite transformed values.")
        return weighted

    fitted = {
        "transformer": transformer,
        "numeric_features": numeric_count,
        "numerical_factor": numeric_weight,
        "categorical_factor": categorical_weight,
        "feature_names": transformer.get_feature_names_out().tolist(),
        "input_note": "Apply clean_inputs, then to_binary_children before transform",
    }
    return apply_weights(raw_train), apply_weights(raw_val), fitted


# 3. K-Means model and seed stability on the SAME validation bookings.
def make_model(k, seed):
    return KMeans(
        n_clusters=k, init="k-means++", n_init=10,
        max_iter=300, random_state=seed,
    )


def fit_with_stability(k, train_features, val_features):
    predictions = []
    primary = None
    started = perf_counter()
    for seed in SEEDS:
        model = make_model(k, seed)
        model.fit(train_features)                 # Training only
        predictions.append(model.predict(val_features))
        if seed == RANDOM_STATE:
            primary = model
    seconds = perf_counter() - started
    pairwise_ari = [
        adjusted_rand_score(predictions[i], predictions[j])
        for i in range(len(predictions))
        for j in range(i + 1, len(predictions))
    ]
    return primary, predictions[0], float(np.mean(pairwise_ari)), seconds


def fixed_silhouette(features, labels, indices):
    sampled = labels[indices]
    if not 2 <= len(np.unique(sampled)) < len(sampled):
        return float("nan")
    return float(silhouette_score(features[indices], sampled))


# 4. Original-unit summaries ensure cluster segments remain interpretable.
def add_profiles(rows, k, approach, partition, bookings, labels):
    frame = bookings.copy()
    frame["cluster"] = labels
    frame["total_nights"] = frame["StaysInWeekendNights"] + frame["StaysInWeekNights"]
    for cluster, group in frame.groupby("cluster"):
        known_children = group["Children"].dropna()
        rows.append({
            "k": k, "approach": approach, "partition": partition,
            "cluster": int(cluster), "bookings": len(group),
            "share_pct": 100 * len(group) / len(frame),
            "median_leadtime": float(group["LeadTime"].median()),
            "median_total_nights": float(group["total_nights"].median()),
            "has_children_pct_of_known": (
                float(100 * known_children.gt(0).mean()) if len(known_children) else float("nan")
            ),
            "main_market_segment": group["MarketSegment"].mode().iat[0],
            "main_room_type": group["ReservedRoomType"].mode().iat[0],
        })


def plot_comparison(table):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib unavailable; CSVs and models were saved.")
        return
    for metric, filename, title in (
        ("ari_vs_baseline", "ari_vs_baseline.png", "Agreement with original baseline"),
        ("silhouette_original_val_space", "fixed_reference_silhouette.png",
         "Silhouette in the ORIGINAL validation feature space"),
        ("smallest_validation_cluster_pct", "smallest_clusters.png",
         "Smallest validation cluster (%)"),
    ):
        pivot = table.pivot(index="k", columns="approach", values=metric)
        ax = pivot.plot.bar(figsize=(8, 4.7), rot=0)
        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(axis="y", alpha=0.2)
        ax.figure.tight_layout()
        ax.figure.savefig(OUTPUT_DIR / filename, dpi=160)
        plt.close(ax.figure)


def main():
    x_train, x_val, original_train, original_val = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    models_dir = OUTPUT_DIR / "models"
    models_dir.mkdir(exist_ok=True)

    # Unique *seven-feature transformed profiles*, not unique full PMS rows.
    unique_train, train_counts = np.unique(x_train, axis=0, return_counts=True)
    unique_val, unique_val_ids = np.unique(x_val, axis=0, return_index=True)
    val_sample = np.random.RandomState(RANDOM_STATE).permutation(len(x_val))[:SILHOUETTE_SAMPLE]
    unique_sample = np.random.RandomState(RANDOM_STATE).permutation(len(unique_val))[:SILHOUETTE_SAMPLE]

    binary_train, binary_val, binary_artifact = binary_children_matrices(original_train, original_val)
    joblib.dump(binary_artifact, models_dir / "binary_children_preprocessor.joblib")

    results, profiles = [], []
    summary = {
        "train_bookings": len(x_train),
        "unique_train_profiles": len(unique_train),
        "repeated_profile_occurrences_train": len(x_train) - len(unique_train),
        "validation_bookings": len(x_val),
        "unique_validation_profiles": len(unique_val),
        "maximum_training_profile_frequency": int(train_counts.max()),
        "test_used": False,
        "outcomes_used": False,
        "interpretation": (
            "Profile uniqueness refers to the original seven-feature representation, "
            "not exact duplicates across all 31 source columns. The HasChildren "
            "experiment is separately standardized and training-weighted. "
            "All cross-approach silhouette scores use the ORIGINAL fixed feature space."
        ),
    }

    print("\nCSE382 K-Means sensitivity | TRAIN + VALIDATION only")
    print(f"Train: {len(x_train):,} bookings; {len(unique_train):,} unique profiles")
    print(f"Validation: {len(x_val):,} bookings; {len(unique_val):,} unique profiles")
    print("Binary feature: Children count -> HasChildren (0 / 1)")
    print("Test rows and cancellation outcomes: NOT selected or scored")

    for k in K_VALUES:
        baseline = joblib.load(BASELINE_MODELS / f"kmeans_k{k}.joblib")
        if baseline.n_features_in_ != x_train.shape[1] or baseline.n_clusters != k:
            raise ValueError(f"Baseline model k={k} incompatible with saved matrices.")
        reference_labels = baseline.predict(x_val)

        experiments = [
            ("original_baseline", baseline, x_train, x_val, None, None),
        ]

        # Children alternative fits K-Means on all training bookings.
        children_model, children_labels, children_stability, children_seconds = (
            fit_with_stability(k, binary_train, binary_val)
        )
        joblib.dump(children_model, models_dir / f"has_children_k{k}.joblib")
        experiments.append(("binary_children", children_model, binary_train, binary_val,
                            children_stability, children_seconds))

        # Unique profiles are fitted ONCE EACH, but evaluated on ALL validation bookings.
        unique_model, unique_labels, unique_stability, unique_seconds = (
            fit_with_stability(k, unique_train, x_val)
        )
        joblib.dump(unique_model, models_dir / f"unique_profile_k{k}.joblib")
        experiments.append(("unique_train_profiles", unique_model, x_train, x_val,
                            unique_stability, unique_seconds))

        for approach, model, x_tr_used, x_val_used, stability, fit_seconds in experiments:
            tr_labels = model.predict(x_tr_used)
            val_labels = model.predict(x_val_used)
            # For unique-profile evaluation, predict original unique validation profiles.
            if approach == "binary_children":
                unique_val_labels = model.predict(binary_val[unique_val_ids])
            else:
                unique_val_labels = model.predict(unique_val)

            sizes = np.bincount(val_labels, minlength=k)
            results.append({
                "k": k, "approach": approach,
                "ari_vs_baseline": float(adjusted_rand_score(reference_labels, val_labels)),
                "seed_stability_ari": stability,  # baseline stability is in k-search CSV
                "silhouette_original_val_space": fixed_silhouette(x_val, val_labels, val_sample),
                "silhouette_original_unique_val_space": fixed_silhouette(
                    unique_val, unique_val_labels, unique_sample
                ),
                "smallest_validation_cluster_pct": float(100 * sizes.min() / len(x_val)),
                "fit_three_seeds_seconds": fit_seconds,
                "n_fit_train_profiles": len(unique_train) if approach == "unique_train_profiles" else len(x_train),
            })
            add_profiles(profiles, k, approach, "train", original_train, tr_labels)
            add_profiles(profiles, k, approach, "validation", original_val, val_labels)

        print(f"\nk={k}: original baseline vs alternatives")
        for row in results[-3:]:
            print(f"  {row['approach']:22s} ARI={row['ari_vs_baseline']:.3f}  "
                  f"fixed-ref silhouette={row['silhouette_original_val_space']:.3f}  "
                  f"unique-ref silhouette={row['silhouette_original_unique_val_space']:.3f}  "
                  f"min cluster={row['smallest_validation_cluster_pct']:.2f}%")

    comparison = pd.DataFrame(results)
    comparison.to_csv(OUTPUT_DIR / "sensitivity_comparison.csv", index=False)
    pd.DataFrame(profiles).to_csv(OUTPUT_DIR / "sensitivity_cluster_profiles.csv", index=False)
    (OUTPUT_DIR / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_comparison(comparison)
    print(f"\nSaved: {OUTPUT_DIR.resolve()}")
    print("No test-set evaluation, no final k chosen.")


if __name__ == "__main__":
    main()
