"""Shared, reproducible evaluation utilities for CSE382 H2 clustering.

NO fitting occurs in this module. All cohorts contain TRAIN or VALIDATION rows.
Test data and cancellation outcomes are never accessed here.

Future use:
- K-Means/GMM: fit on full train, predict validation; use validation cohort
  for inductive evaluation.
- K-Means/GMM/Agglomerative: separately fit and score each method on the
  same fixed 10,000-row training cohort for common-cohort benchmarking.
- DBSCAN: work on the separate unique-training-profile cohort. Refit all
  comparison algorithms on that identical unique-profile cohort.
"""

from pathlib import Path
from scipy.spatial.distance import cdist
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


DEFAULT_DATA = Path("outputs/clustering_preprocessing/core_7features_50_50.npz")
DEFAULT_OUT = Path("outputs/clustering_evaluation")
RANDOM_STATE = 42
COMMON_TRAIN_ROWS = 10_000
SILHOUETTE_SAMPLE_ROWS = 2_000


def load_train_validation(path=DEFAULT_DATA):
    """Read ONLY train and validation arrays; never retrieve X_test."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run clustering_preprocessing.py first.")

    with np.load(path, allow_pickle=False) as archive:
        required = {"X_train", "X_validation", "train_row_ids", "validation_row_ids"}
        if not required.issubset(archive.files):
            raise ValueError(f"Archive is missing arrays: {sorted(required - set(archive.files))}")
        x_train = np.asarray(archive["X_train"], dtype=np.float64)
        x_validation = np.asarray(archive["X_validation"], dtype=np.float64)
        train_ids = np.asarray(archive["train_row_ids"], dtype=np.int64)
        validation_ids = np.asarray(archive["validation_row_ids"], dtype=np.int64)

    for label, matrix, ids in (
        ("train", x_train, train_ids),
        ("validation", x_validation, validation_ids),
    ):
        if matrix.ndim != 2 or matrix.shape[0] != len(ids) or not len(ids):
            raise ValueError(f"{label}: invalid matrix shape or row IDs")
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{label}: duplicate source-row IDs")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{label}: NaN or infinite feature values")

    if x_train.shape[1] != x_validation.shape[1]:
        raise ValueError("Train and validation have different feature widths")
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("Train and validation source-row IDs overlap")

    return x_train, x_validation, train_ids, validation_ids


def _sample_positions(total_rows, wanted_rows, seed):
    """Fixed uniform sample without replacement, returned in source order."""
    if total_rows < 1 or wanted_rows < 1:
        raise ValueError("Sample sizes must be positive")
    rng = np.random.RandomState(seed)
    return np.sort(rng.permutation(total_rows)[:min(total_rows, wanted_rows)])


def make_cohorts(
    x_train,
    train_ids,
    validation_ids,
    common_rows=COMMON_TRAIN_ROWS,
    silhouette_rows=SILHOUETTE_SAMPLE_ROWS,
    seed=RANDOM_STATE,
):
    """Freeze sample positions and all exact-unique transformed train profiles.

    A profile is one exact row of the *already weighted*, 20-column training
    matrix; different original bookings may have identical profiles.
    """
    if len(x_train) != len(train_ids):
        raise ValueError("Train matrix and IDs have different row counts")
    if len(np.unique(train_ids)) != len(train_ids):
        raise ValueError("Training IDs must be unique")

    common_pos = _sample_positions(len(train_ids), common_rows, seed)
    _, first_positions, profile_counts = np.unique(
        np.asarray(x_train, dtype=np.float64),
        axis=0,
        return_index=True,
        return_counts=True,
    )
    # np.unique sorts unique vectors; restore first-occurrence source order.
    order = np.argsort(first_positions)
    unique_pos = first_positions[order].astype(np.int64)
    counts = profile_counts[order].astype(np.int64)

    return {
        "common_train_positions": common_pos,
        "unique_train_positions": unique_pos,
        "unique_train_profile_counts": counts,
        "validation_positions": np.arange(len(validation_ids), dtype=np.int64),
        # These sample *positions* are relative to their cohort matrices.
        "common_silhouette_positions": _sample_positions(len(common_pos), silhouette_rows, seed),
        "unique_silhouette_positions": _sample_positions(len(unique_pos), silhouette_rows, seed),
        "validation_silhouette_positions": _sample_positions(len(validation_ids), silhouette_rows, seed),
    }


def _sha256_array(array):
    """Stable hash of an integer-ID array or little-endian float64 matrix."""
    array = np.asarray(array)
    if array.dtype.kind in "iu":
        standard = np.ascontiguousarray(array, dtype="<i8")
    elif array.dtype.kind == "f":
        standard = np.ascontiguousarray(array, dtype="<f8")
    else:
        raise ValueError("Only integer IDs and floating-point matrices can be hashed")
    return hashlib.sha256(standard.tobytes()).hexdigest()


def save_cohorts(out_dir, cohorts, x_train, x_validation, train_ids, validation_ids, seed=RANDOM_STATE):
    """Write fixed row IDs, positions, counts and provenance to disk."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    common_pos = cohorts["common_train_positions"]
    unique_pos = cohorts["unique_train_positions"]
    counts = cohorts["unique_train_profile_counts"]
    val_pos = cohorts["validation_positions"]

    if counts.sum() != len(train_ids):
        raise ValueError("Unique-profile frequencies do not sum to training rows")
    if not np.array_equal(val_pos, np.arange(len(validation_ids))):
        raise ValueError("Validation cohort must include all validation rows")
    if np.unique(x_train[unique_pos], axis=0).shape[0] != len(unique_pos):
        raise ValueError("Unique cohort still contains duplicate profiles")

    np.savez_compressed(out_dir / "frozen_cohorts.npz", **cohorts)

    pd.DataFrame({
        "matrix_position": common_pos,
        "source_row": train_ids[common_pos],
    }).to_csv(out_dir / "common_train_10000.csv", index=False)

    pd.DataFrame({
        "matrix_position": unique_pos,
        "source_row": train_ids[unique_pos],
        "profile_frequency": counts,
    }).to_csv(out_dir / "unique_train_profiles.csv", index=False)

    pd.DataFrame({
        "matrix_position": val_pos,
        "source_row": validation_ids,
    }).to_csv(out_dir / "validation_rows.csv", index=False)

    sample_pos = cohorts["validation_silhouette_positions"]
    pd.DataFrame({
        "matrix_position": sample_pos,
        "source_row": validation_ids[sample_pos],
    }).to_csv(out_dir / "validation_silhouette_2000.csv", index=False)

    metadata = {
        "purpose": "Shared training-only cohorts and fixed validation references for clustering evaluation",
        "seed": int(seed),
        "n_training": int(len(train_ids)),
        "n_validation": int(len(validation_ids)),
        "n_features": int(x_train.shape[1]),
        "n_common_train": int(len(common_pos)),
        "n_unique_train_profiles": int(len(unique_pos)),
        "n_repeated_profile_occurrences": int(len(train_ids) - len(unique_pos)),
        "n_validation_silhouette_sample": int(len(sample_pos)),
        "train_matrix_sha256": _sha256_array(x_train),
        "validation_matrix_sha256": _sha256_array(x_validation),
        "train_row_ids_sha256": _sha256_array(train_ids),
        "validation_row_ids_sha256": _sha256_array(validation_ids),
        "profile_definition": "Exact equality across the 20 weighted, transformed training columns",
        "common_cohort_rule": "Uniform sample of 10000 train rows, seed=42, without replacement",
        "unique_cohort_rule": "First occurrence of each exact transformed train profile; counts preserve multiplicity separately",
        "test_used": False,
        "fit_performed": False,
        "important": (
            "Cross-algorithm comparisons require the same cohort, preprocessing, "
            "metric convention, and comparable fitting protocol. Unique profiles "
            "discard booking frequency unless explicitly supplied as sample weights."
        ),
    }
    (out_dir / "cohort_protocol.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


def load_and_check_cohorts(out_dir, x_train, x_validation, train_ids, validation_ids):
    """Load frozen cohorts and verify the source matrices have not changed."""
    out_dir = Path(out_dir)
    metadata = json.loads((out_dir / "cohort_protocol.json").read_text(encoding="utf-8"))
    expected = {
        "train_matrix_sha256": _sha256_array(x_train),
        "validation_matrix_sha256": _sha256_array(x_validation),
        "train_row_ids_sha256": _sha256_array(train_ids),
        "validation_row_ids_sha256": _sha256_array(validation_ids),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Saved cohort source mismatch: {key}")

    with np.load(out_dir / "frozen_cohorts.npz", allow_pickle=False) as saved:
        cohorts = {key: saved[key] for key in saved.files}
    required = {
        "common_train_positions", "unique_train_positions", "unique_train_profile_counts",
        "validation_positions", "common_silhouette_positions",
        "unique_silhouette_positions", "validation_silhouette_positions",
    }
    if set(cohorts) != required:
        raise ValueError("Frozen cohort file has missing or unexpected fields")
    if cohorts["unique_train_profile_counts"].sum() != len(train_ids):
        raise ValueError("Frozen unique-profile frequencies are inconsistent")
    return cohorts, metadata



def full_silhouette_chunked(matrix, labels, batch_rows=256):
    """Compute exact full-data Euclidean silhouette using bounded memory.

    Memory O(batch_rows * n) rather than O(n^2); runtime remains quadratic.
    Includes duplicated profiles faithfully; singleton-cluster samples score 0.
    """
    x = np.asarray(matrix, dtype=np.float64)
    y = np.asarray(labels)
    if x.ndim != 2 or y.shape != (len(x),) or len(x) < 3:
        raise ValueError("Invalid full silhouette inputs")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    clusters, encoded = np.unique(y, return_inverse=True)
    n_clusters = len(clusters)
    if not 2 <= n_clusters < len(x):
        raise ValueError("Silhouette requires at least two clusters")
    count = np.bincount(encoded)
    indices = [np.flatnonzero(encoded == j) for j in range(n_clusters)]
    total_silhouette = 0.0
    for start in range(0, len(x), batch_rows):
        stop = min(start + batch_rows, len(x))
        block = cdist(x[start:stop], x, metric="euclidean")
        mean_to = np.column_stack([
            block[:, members].sum(axis=1) / count[j]
            for j, members in enumerate(indices)
        ])
        local_own = encoded[start:stop]
        own_sum = mean_to[np.arange(stop - start), local_own] * count[local_own]
        own_den = np.maximum(count[local_own] - 1, 1)
        own = own_sum / own_den
        mean_to[np.arange(stop - start), local_own] = np.inf
        other = mean_to.min(axis=1)
        denominator = np.maximum(own, other)
        silhouette = np.divide(
            other - own, denominator, out=np.zeros_like(own), where=denominator > 0
        )
        silhouette[count[local_own] == 1] = 0.0
        total_silhouette += float(silhouette.sum())
    return total_silhouette / len(x)


def evaluate_labels(matrix, labels, silhouette_positions=None, noise_label=-1):
    """Common intrinsic metrics; noise is excluded from DBSCAN metrics.

    Use a previously saved fixed sample in `silhouette_positions` for fair,
    repeatable comparisons. If None, computes full O(n^2) silhouette: this
    can be expensive on 10k+ rows.

    DBSCAN convention: any `noise_label` points are excluded from silhouette,
    DB and CH; their percentage is reported separately. This changes the
    scored population, so DBSCAN scores must be accompanied by noise fraction.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    labels = np.asarray(labels)
    if matrix.ndim != 2 or labels.ndim != 1 or len(matrix) != len(labels):
        raise ValueError("Features and labels have incompatible dimensions")
    if not np.isfinite(matrix).all():
        raise ValueError("Features contain missing or infinite values")

    mask = labels != noise_label
    included_labels = labels[mask]
    count_clusters = len(np.unique(included_labels))
    valid_full = 2 <= count_clusters < mask.sum()

    result = {
        "n_rows": int(len(matrix)),
        "n_scored_rows": int(mask.sum()),
        "n_noise": int((~mask).sum()),
        "noise_fraction": float((~mask).mean()),
        "n_clusters_excluding_noise": int(count_clusters),
        "silhouette": None,
        "silhouette_rows": 0,
        "davies_bouldin": None,
        "calinski_harabasz": None,
    }
    if not valid_full:
        return result

    scored_x = matrix[mask]
    result["davies_bouldin"] = float(davies_bouldin_score(scored_x, included_labels))
    result["calinski_harabasz"] = float(calinski_harabasz_score(scored_x, included_labels))

    if silhouette_positions is None:
        # Exact, all included rows, bounded-memory computation.
        result["silhouette_rows"] = int(len(scored_x))
        result["silhouette"] = float(full_silhouette_chunked(scored_x, included_labels))
    else:
        sample = np.asarray(silhouette_positions, dtype=np.int64)
        if sample.ndim != 1 or (sample.size and (sample.min() < 0 or sample.max() >= len(matrix))):
            raise ValueError("Invalid silhouette sample positions")
        sample = sample[mask[sample]]
        result["silhouette_rows"] = int(len(sample))
        sampled_labels = labels[sample]
        if 2 <= len(np.unique(sampled_labels)) < len(sample):
            result["silhouette"] = float(silhouette_score(matrix[sample], sampled_labels))
    return result


def ari_on_same_rows(labels_a, labels_b, row_ids_a, row_ids_b):
    """ARI is meaningful only when both label vectors refer to identical rows."""
    row_ids_a = np.asarray(row_ids_a)
    row_ids_b = np.asarray(row_ids_b)
    if not np.array_equal(row_ids_a, row_ids_b):
        raise ValueError("ARI requires matching row IDs in matching order")
    if len(labels_a) != len(row_ids_a) or len(labels_b) != len(row_ids_b):
        raise ValueError("ARI label/ID length mismatch")
    return float(adjusted_rand_score(labels_a, labels_b))
