"""CSE382 H2: K-Means representation sensitivity (training + validation only).

Compare k=4 and k=6 while changing ONE representation choice at a time:
  * Numerical/categorical distance share: 30/70, 50/50, or 70/30.
  * Replace ReservedRoomType with CustomerType or DistributionChannel.

Evaluation uses the SAME baseline validation observations and baseline 50/50
feature space for every silhouette score. ARI compares assignments to the
original model on the SAME validation bookings. No test rows or outcomes are
used to fit, select, or evaluate any model.

Run from project root:
    python clustering_kmeans_representation.py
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
from clustering_preprocessing import clean_inputs, LOG_NUMERIC, COUNT_NUMERIC, CATEGORICAL


DATA_FILE = Path("data/raw/H2.csv")
SPLIT_FILE = Path("outputs/clustering/split_indices_FINAL.csv")
MATRIX_FILE = Path("outputs/clustering_preprocessing/core_7features_50_50.npz")
MODEL_DIR = Path("outputs/clustering_kmeans/k_search/models")
OUTPUT_DIR = Path("outputs/clustering_kmeans/representation_sensitivity")

K_VALUES = (4, 6)
SEEDS = (42, 7, 21)
SAMPLE_SIZE = 2000
N_NUMERIC = len(LOG_NUMERIC) + len(COUNT_NUMERIC)

# The original 50/50 representation is always our common scoring geometry.
# The alternatives change only one modeling decision at a time.
EXPERIMENTS = [
    ("original_50_50", "ReservedRoomType", 0.50),
    ("numerical_30_70", "ReservedRoomType", 0.30),
    ("numerical_70_30", "ReservedRoomType", 0.70),
    ("customer_type_50_50", "CustomerType", 0.50),
    ("distribution_channel_50_50", "DistributionChannel", 0.50),
]


def load_inputs():
    """Load original booking columns and existing train/validation assignments."""
    if not MATRIX_FILE.exists():
        raise FileNotFoundError(f"Missing {MATRIX_FILE}; run preprocessing first.")
    with np.load(MATRIX_FILE, allow_pickle=False) as archive:
        required = {"X_train", "X_validation", "train_row_ids", "validation_row_ids"}
        if not required.issubset(archive.files):
            raise ValueError("Preprocessing archive is missing required arrays.")
        reference_train = np.asarray(archive["X_train"], dtype=float)
        reference_validation = np.asarray(archive["X_validation"], dtype=float)
        train_ids = archive["train_row_ids"]
        validation_ids = archive["validation_row_ids"]

    if reference_train.shape[1] <= N_NUMERIC or reference_validation.shape[1] != reference_train.shape[1]:
        raise ValueError("Unexpected baseline representation shape.")
    for name, matrix, ids in (("train", reference_train, train_ids),
                              ("validation", reference_validation, validation_ids)):
        if len(ids) != len(matrix) or len(np.unique(ids)) != len(ids):
            raise ValueError(f"Incorrect row IDs for {name}.")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite matrix values for {name}.")
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("Train and validation row IDs overlap.")

    saved_split = pd.read_csv(SPLIT_FILE).set_index("source_row")
    if not saved_split.index.is_unique:
        raise ValueError("Repeated source_row values in saved split.")
    for name, ids in (("train", train_ids), ("validation", validation_ids)):
        if not saved_split.loc[ids, "split"].eq(name).all():
            raise ValueError(f"The {name} matrix does not match the final split.")

    # Only seven original features and two alternative booking-time candidates
    # are extracted. Outcome fields are never used by this script.
    source, _ = prepare_common_data(DATA_FILE)
    columns = list(LOG_NUMERIC) + list(COUNT_NUMERIC) + list(CATEGORICAL) + [
        "CustomerType", "DistributionChannel"
    ]
    if not source.index.is_unique:
        raise ValueError("Original source indices are not unique.")
    train = source.loc[train_ids, columns].copy()
    validation = source.loc[validation_ids, columns].copy()
    return reference_train, reference_validation, train, validation


def clean_category(values):
    """Strip text labels; preserve missing values as an explicit category."""
    return (
        values.astype("string").str.strip().replace("", pd.NA)
        .fillna("MISSING").astype(str)
    )


def prepare_replacement_frames(train, validation, category_name):
    """Clean numerical values and the two categorical inputs consistently."""
    def prepare(frame):
        result = clean_inputs(frame)  # Checks required numbers and Children.
        result[category_name] = clean_category(frame[category_name])
        return result

    return prepare(train), prepare(validation)


def replacement_matrices(train, validation, replacement):
    """Fit a NEW encoder/scaler only on training for the substituted feature."""
    if replacement not in ("CustomerType", "DistributionChannel"):
        raise ValueError("Unsupported categorical replacement")

    train, validation = prepare_replacement_frames(train, validation, replacement)
    categorical = ["MarketSegment", replacement]

    transform = ColumnTransformer([
        ("log", Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]), list(LOG_NUMERIC)),
        ("counts", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), list(COUNT_NUMERIC)),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], remainder="drop", sparse_threshold=0)

    x_train = np.asarray(transform.fit_transform(train), dtype=float)
    x_validation = np.asarray(transform.transform(validation), dtype=float)

    # Expected squared distance between two independent TRAIN rows is
    # twice the sum of TRAIN column variances.
    numerical_distance = float(2 * np.var(x_train[:, :N_NUMERIC], axis=0).sum())
    categorical_distance = float(2 * np.var(x_train[:, N_NUMERIC:], axis=0).sum())
    if numerical_distance <= 0 or categorical_distance <= 0:
        raise ValueError("Numerical or categorical block has zero variance.")

    numerical_factor = float(np.sqrt(0.50 / numerical_distance))
    categorical_factor = float(np.sqrt(0.50 / categorical_distance))

    def weight(matrix):
        weighted = matrix.copy()
        weighted[:, :N_NUMERIC] *= numerical_factor
        weighted[:, N_NUMERIC:] *= categorical_factor
        if not np.isfinite(weighted).all():
            raise ValueError("A replacement matrix contains non-finite values.")
        return weighted

    artifact = {
        "preprocessor": transform,
        "input_features": list(LOG_NUMERIC) + list(COUNT_NUMERIC) + categorical,
        "numeric_columns": N_NUMERIC,
        "numeric_factor": numerical_factor,
        "categorical_factor": categorical_factor,
        "feature_names": transform.get_feature_names_out().tolist(),
        "note": "Clean categories, transform with training-fitted preprocessor, apply saved weights",
    }
    return weight(x_train), weight(x_validation), artifact


def weighted_baseline(x_train, x_validation, numerical_share):
    """Reweight baseline 50/50 matrices without refitting preprocessing."""
    numeric_ratio = np.sqrt(numerical_share / 0.50)
    category_ratio = np.sqrt((1.0 - numerical_share) / 0.50)

    def weight(matrix):
        result = matrix.copy()
        result[:, :N_NUMERIC] *= numeric_ratio
        result[:, N_NUMERIC:] *= category_ratio
        return result

    return weight(x_train), weight(x_validation)


def make_model(k, seed):
    return KMeans(n_clusters=k, init="k-means++", n_init=10,
                  max_iter=300, random_state=seed)


def fixed_reference_silhouette(reference_validation, labels, sample):
    subset_labels = labels[sample]
    if len(np.unique(subset_labels)) < 2:
        return float("nan")
    return float(silhouette_score(reference_validation[sample], subset_labels))


def add_profiles(rows, name, k, frame, predictions):
    """Summarize segments in original booking units, not weighted coordinates."""
    clustered = frame.copy()
    clustered["cluster"] = predictions
    clustered["total_nights"] = (
        clustered["StaysInWeekendNights"] + clustered["StaysInWeekNights"]
    )
    for cluster, group in clustered.groupby("cluster"):
        known_children = group["Children"].dropna()
        rows.append({
            "experiment": name,
            "k": k,
            "cluster": int(cluster),
            "bookings": int(len(group)),
            "validation_share_percent": float(100 * len(group) / len(frame)),
            "lead_time_median": float(group["LeadTime"].median()),
            "nights_median": float(group["total_nights"].median()),
            "has_children_percent": float(100 * known_children.gt(0).mean())
                if len(known_children) else float("nan"),
            "top_market_segment": group["MarketSegment"].mode().iat[0].strip(),
            "top_room_type": group["ReservedRoomType"].mode().iat[0].strip(),
        })


def save_plots(results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib missing: plots skipped; CSVs and models saved.")
        return

    for metric, title, filename in (
        ("ari_vs_original", "Agreement with original labels (validation ARI)", "ari_vs_original.png"),
        ("fixed_reference_silhouette", "Silhouette scored in original 50/50 space", "fixed_reference_silhouette.png"),
        ("stability_ari", "Assignment stability across seeds", "stability_ari.png"),
        ("smallest_cluster_percent", "Smallest validation cluster (%)", "smallest_cluster_percent.png"),
    ):
        pivot = results.pivot(index="experiment", columns="k", values=metric)
        ax = pivot.plot.bar(rot=28, figsize=(9.5, 5))
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(metric.replace("_", " "))
        ax.grid(axis="y", alpha=0.2)
        ax.figure.tight_layout()
        ax.figure.savefig(OUTPUT_DIR / filename, dpi=150)
        plt.close(ax.figure)


def main():
    base_train, base_validation, raw_train, raw_validation = load_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = OUTPUT_DIR / "models"
    model_dir.mkdir(exist_ok=True)

    sample = np.random.RandomState(42).permutation(len(base_validation))[:SAMPLE_SIZE]
    results, profiles = [], []
    replacements = {}

    print("\nCSE382 K-Means representation sensitivity (TRAIN + VALIDATION only)")
    print(f"Training: {base_train.shape}, validation: {base_validation.shape}")
    print("All silhouette comparisons use the SAME 2,000 validation bookings")
    print("and the SAME original 50/50 feature geometry.")
    print("Test matrix and cancellation outcome: NOT used.")

    for experiment, categorical_choice, numerical_share in EXPERIMENTS:
        if experiment == "original_50_50":
            x_train, x_val = base_train, base_validation
        elif categorical_choice == "ReservedRoomType":
            x_train, x_val = weighted_baseline(base_train, base_validation, numerical_share)
        else:
            if experiment not in replacements:
                replacements[experiment] = replacement_matrices(
                    raw_train, raw_validation, categorical_choice
                )
                joblib.dump(replacements[experiment][2],
                            model_dir / f"preprocessing_{experiment}.joblib")
            x_train, x_val, _ = replacements[experiment]

        for k in K_VALUES:
            original = joblib.load(MODEL_DIR / f"kmeans_k{k}.joblib")
            if original.n_features_in_ != base_validation.shape[1]:
                raise ValueError("Original model expects a different baseline width.")
            original_labels = original.predict(base_validation)

            labels_per_seed = []
            primary_model = None
            started = perf_counter()
            for seed in SEEDS:
                if experiment == "original_50_50" and seed == 42:
                    candidate = original  # Do not refit the reference model.
                else:
                    candidate = make_model(k, seed)
                    candidate.fit(x_train)   # Only train rows influence centroids.
                labels = candidate.predict(x_val)
                labels_per_seed.append(labels)
                if seed == 42:
                    primary_model = candidate
            fit_seconds = perf_counter() - started

            candidate_labels = labels_per_seed[0]
            stability = float(np.mean([
                adjusted_rand_score(labels_per_seed[i], labels_per_seed[j])
                for i in range(len(SEEDS)) for j in range(i + 1, len(SEEDS))
            ]))
            sizes = np.bincount(candidate_labels, minlength=k)
            record = {
                "experiment": experiment,
                "k": k,
                "numerical_share": numerical_share,
                "categorical_share": 1.0 - numerical_share,
                "categorical_feature": categorical_choice,
                "encoded_width": int(x_train.shape[1]),
                "ari_vs_original": float(adjusted_rand_score(original_labels, candidate_labels)),
                "fixed_reference_silhouette": fixed_reference_silhouette(
                    base_validation, candidate_labels, sample
                ),
                "stability_ari": stability,
                "smallest_cluster_percent": float(100 * sizes.min() / len(x_val)),
                "largest_cluster_percent": float(100 * sizes.max() / len(x_val)),
                "fit_and_stability_seconds": float(fit_seconds),
            }
            results.append(record)
            add_profiles(profiles, experiment, k, raw_validation, candidate_labels)
            if experiment != "original_50_50":
                joblib.dump(primary_model, model_dir / f"{experiment}_k{k}.joblib")

            print(f"{experiment:27s} k={k}  "
                  f"ARI={record['ari_vs_original']:.3f}  "
                  f"fixed-ref Sil={record['fixed_reference_silhouette']:.3f}  "
                  f"seed ARI={stability:.3f}  "
                  f"min cluster={record['smallest_cluster_percent']:.2f}%")

    results_table = pd.DataFrame(results)
    results_table.to_csv(OUTPUT_DIR / "representation_comparison.csv", index=False)
    pd.DataFrame(profiles).to_csv(OUTPUT_DIR / "validation_cluster_profiles.csv", index=False)

    metadata = {
        "k_values": list(K_VALUES),
        "random_seeds": list(SEEDS),
        "fixed_silhouette_sample_size": SAMPLE_SIZE,
        "reference_geometry": "original seven-feature 50/50 validation matrix",
        "weight_calibration": "training only; original weights scaled by sqrt(new_share/0.50)",
        "changed_one_setting_at_a_time": True,
        "test_used": False,
        "outcome_used": False,
        "warning": "ARI measures agreement, not quality; review profile interpretability too.",
    }
    (OUTPUT_DIR / "protocol.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    save_plots(results_table)
    print(f"\nSaved comparison in: {OUTPUT_DIR.resolve()}")
    print("No final configuration selected; no test-set evaluation performed.")


if __name__ == "__main__":
    main()
