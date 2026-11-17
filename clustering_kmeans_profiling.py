"""Profile saved K-Means clusters for k=4, 6, 10 in original H2 units.

Run from the MLprojectasu project root:
    python clustering_kmeans_profiling.py

Uses training and validation ONLY. No refitting, test data, or outcomes.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common_preprocessing import prepare_common_data


DATA_FILE = Path("data/raw/H2.csv")
SPLIT_FILE = Path("outputs/clustering/split_indices_FINAL.csv")
MATRIX_FILE = Path("outputs/clustering_preprocessing/core_7features_50_50.npz")
MODEL_DIR = Path("outputs/clustering_kmeans/k_search/models")
OUTPUT_DIR = Path("outputs/clustering_kmeans/profiles")
K_VALUES = (4, 6, 10)

NUMERIC = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children"
]
CATEGORICAL = ["MarketSegment", "ReservedRoomType"]
FEATURES = NUMERIC + CATEGORICAL


def load_inputs():
    """Load training and validation arrays and match them to original row IDs."""
    raw_data, _ = prepare_common_data(DATA_FILE)

    with np.load(MATRIX_FILE, allow_pickle=False) as saved:
        x_train = saved["X_train"]
        x_validation = saved["X_validation"]
        train_ids = saved["train_row_ids"]
        validation_ids = saved["validation_row_ids"]

    assignments = pd.read_csv(SPLIT_FILE).set_index("source_row")

    for label, matrix, row_ids in (
        ("train", x_train, train_ids),
        ("validation", x_validation, validation_ids),
    ):
        if len(matrix) != len(row_ids) or len(np.unique(row_ids)) != len(row_ids):
            raise ValueError(f"Invalid row IDs for {label}.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite features in {label}.")
        if not assignments.loc[row_ids, "split"].eq(label).all():
            raise ValueError(f"Saved {label} IDs disagree with the finalized split.")

    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("Training and validation row IDs overlap.")

    return raw_data, {
        "train": (x_train, train_ids),
        "validation": (x_validation, validation_ids),
    }


def make_profiles(raw_data, row_ids, labels, k, partition):
    """Summarize cluster characteristics using ORIGINAL, unscaled features."""
    bookings = raw_data.loc[row_ids, FEATURES].copy()
    bookings["cluster"] = labels
    bookings["total_nights"] = (
        bookings["StaysInWeekendNights"] + bookings["StaysInWeekNights"]
    )

    for column in CATEGORICAL:
        bookings[column] = bookings[column].astype("string").str.strip().fillna("MISSING")

    summaries = []
    categorical_rows = []
    n_partition = len(bookings)

    for cluster, group in bookings.groupby("cluster", sort=True):
        count = len(group)
        children_known = group["Children"].dropna()
        row = {
            "k": k,
            "partition": partition,
            "cluster": int(cluster),
            "bookings": count,
            "partition_share_pct": 100 * count / n_partition,
            "lead_time_median": group["LeadTime"].median(),
            "lead_time_mean": group["LeadTime"].mean(),
            "weekend_nights_median": group["StaysInWeekendNights"].median(),
            "weekday_nights_median": group["StaysInWeekNights"].median(),
            "total_nights_median": group["total_nights"].median(),
            "total_nights_mean": group["total_nights"].mean(),
            "adults_mean": group["Adults"].mean(),
            "children_mean": group["Children"].mean(),
            "children_missing": int(group["Children"].isna().sum()),
            "has_children_pct_of_known": (
                100 * children_known.gt(0).mean() if len(children_known) else np.nan
            ),
        }

        for column, prefix in (
            ("MarketSegment", "market_segment"),
            ("ReservedRoomType", "reserved_room"),
        ):
            counts = group[column].value_counts(dropna=False)
            row[f"top_{prefix}"] = str(counts.index[0])
            row[f"top_{prefix}_pct"] = 100 * counts.iloc[0] / count

            for category, frequency in counts.items():
                categorical_rows.append({
                    "k": k,
                    "partition": partition,
                    "cluster": int(cluster),
                    "feature": column,
                    "category": str(category),
                    "count": int(frequency),
                    "within_cluster_pct": 100 * frequency / count,
                })

        summaries.append(row)

    return summaries, categorical_rows


def save_size_charts(profiles):
    """Create a train/validation cluster-share chart for each candidate k."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not installed: charts skipped, CSV profiles saved.")
        return

    for k in K_VALUES:
        subset = profiles.loc[profiles["k"] == k]
        shares = subset.pivot(
            index="cluster", columns="partition", values="partition_share_pct"
        ).reindex(columns=["train", "validation"])

        ax = shares.plot.bar(figsize=(8, 4.5), rot=0)
        ax.set_title(f"K-Means k={k}: cluster shares by partition")
        ax.set_xlabel("Cluster label (arbitrary ID)")
        ax.set_ylabel("Share of partition (%)")
        ax.grid(axis="y", alpha=0.2)
        ax.figure.tight_layout()
        ax.figure.savefig(OUTPUT_DIR / f"cluster_shares_k{k}.png", dpi=160)
        plt.close(ax.figure)


def main():
    raw_data, partitions = load_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    profile_rows = []
    category_rows = []

    for k in K_VALUES:
        model = joblib.load(MODEL_DIR / f"kmeans_k{k}.joblib")
        if model.n_clusters != k:
            raise ValueError(f"Wrong model loaded for k={k}.")

        for partition, (matrix, row_ids) in partitions.items():
            if model.n_features_in_ != matrix.shape[1]:
                raise ValueError(f"Feature mismatch for k={k}.")

            labels = model.predict(matrix)  # Does not retrain centroids
            if len(np.unique(labels)) != k:
                print(f"Note: k={k}, {partition} contains fewer than {k} populated clusters.")

            profiles, categories = make_profiles(
                raw_data, row_ids, labels, k, partition
            )
            profile_rows.extend(profiles)
            category_rows.extend(categories)

    profiles = pd.DataFrame(profile_rows)
    categories = pd.DataFrame(category_rows)

    profiles.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)
    categories.to_csv(OUTPUT_DIR / "categorical_breakdown.csv", index=False)
    save_size_charts(profiles)

    print("\nSaved profiles:", OUTPUT_DIR.resolve())
    print("K values:", K_VALUES)
    print("Training and validation only; test and IsCanceled not used.")
    print("\nTraining profiles (selected columns):")
    display = [
        "k", "cluster", "bookings", "partition_share_pct", "lead_time_median",
        "total_nights_median", "has_children_pct_of_known", "top_market_segment",
        "top_reserved_room",
    ]
    print(profiles.loc[profiles["partition"] == "train", display]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
