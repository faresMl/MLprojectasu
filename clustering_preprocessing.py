"""
CSE382 H2: Seven-feature clustering preprocessing.

- Use the finalized chronological split.
- Fit preprocessing using training bookings only.
- Save numerical matrices for future K-Means experiments.

No bookings are removed and no K-Means model is trained.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from common_preprocessing import prepare_common_data


# =====================================================
# BLOCK 1: Paths and seven approved baseline features
# =====================================================

DATA = Path("data/raw/H2.csv")
SPLITS = Path("outputs/clustering/split_indices_FINAL.csv")
OUT = Path("outputs/clustering_preprocessing")

LOG_NUMERIC = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
]

COUNT_NUMERIC = [
    "Adults",
    "Children",
]

CATEGORICAL = [
    "MarketSegment",
    "ReservedRoomType",
]

NUMERIC = LOG_NUMERIC + COUNT_NUMERIC
FEATURES = NUMERIC + CATEGORICAL

# Initial modeling assumption:
# Equal expected squared-distance contribution from
# numerical and categorical blocks.
NUMERICAL_SHARE = 0.50


# =====================================================
# BLOCK 2: Consistent, non-fitted data cleaning
# =====================================================

def clean_inputs(frame):
    """Clean selected features without learning from data."""

    result = frame[FEATURES].copy()

    # Ensure numerical features contain numerical values.
    for column in NUMERIC:
        original_values = result[column]
        converted = pd.to_numeric(
            original_values, errors="coerce"
        )

        # An invalid text value is not genuine missing data.
        invalid = original_values.notna() & converted.isna()

        if invalid.any():
            row = original_values.index[invalid][0]
            value = original_values.loc[row]

            raise ValueError(
                f"Invalid numerical text in {column}, "
                f"row {row}: {value!r}"
            )

        result[column] = converted

    if result[LOG_NUMERIC].isna().any().any():
        raise ValueError(
            "Missing lead time or stay length found."
        )

    # log1p requires nonnegative inputs.
    if result[NUMERIC].lt(0).any().any():
        raise ValueError(
            "Negative numerical feature found."
        )

    # Missing Children values are allowed:
    # the training-fitted imputer will handle them.
    if not np.isfinite(
        result[NUMERIC].fillna(0).to_numpy(dtype=float)
    ).all():
        raise ValueError("Infinite numerical value found.")

    # Remove whitespace from categorical labels.
    for column in CATEGORICAL:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .fillna("MISSING")
            .astype(str)
        )

    return result


# =====================================================
# BLOCK 3: Load the finalized chronological split
# =====================================================

def get_splits(df):
    """Reuse saved split IDs without splitting again."""

    if not SPLITS.is_file():
        raise FileNotFoundError(
            "Run python clustering_split.py first."
        )

    saved = pd.read_csv(SPLITS)

    required = {
        "source_row",
        "estimated_booking_date",
        "split",
    }

    if not required.issubset(saved.columns):
        raise ValueError("Split CSV is missing columns.")

    if (
        len(saved) != len(df)
        or not saved["source_row"].is_unique
        or set(saved["source_row"]) != set(df.index)
    ):
        raise ValueError(
            "Split row IDs do not match H2 data."
        )

    # Align each assignment with its original row ID.
    saved = (
        saved.set_index("source_row")
        .reindex(df.index)
    )

    groups = saved["split"]

    if set(groups) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split labels.")

    dates = pd.to_datetime(
        saved["estimated_booking_date"],
        errors="coerce",
    )

    # Training must precede validation, which must
    # precede testing.
    if dates.isna().any() or not (
        dates[groups.eq("train")].max()
        < dates[groups.eq("validation")].min()
        < dates[groups.eq("test")].min()
    ):
        raise ValueError(
            "The saved split is not chronological."
        )

    return {
        name: df.loc[groups.eq(name)].copy()
        for name in ["train", "validation", "test"]
    }


# =====================================================
# BLOCK 4: Build preprocessing transformations
# =====================================================

def build_preprocessor():
    """Define numerical and categorical transformations."""

    # Log-transform skewed positive/count features,
    # then standardize using training statistics.
    log_pipeline = Pipeline([
        (
            "log1p",
            FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one",
            ),
        ),
        ("scale", StandardScaler()),
    ])

    # Replace missing values using training medians,
    # then standardize the adult/child counts.
    count_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    # Encode categorical values into numerical columns.
    # Unknown validation/test categories are tolerated.
    categorical_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        [
            ("log", log_pipeline, LOG_NUMERIC),
            ("count", count_pipeline, COUNT_NUMERIC),
            ("cat", categorical_encoder, CATEGORICAL),
        ],
        sparse_threshold=0,
    )


# =====================================================
# BLOCK 5: Run preprocessing and calibrate weighting
# =====================================================


def transform_with_saved_preprocessor(
    bookings,
    path=OUT / "fitted_preprocessor.joblib"
):
    """Transform bookings without fitting anything again."""

    # Load only a trusted joblib file from this project.
    saved = joblib.load(path)

    if list(saved["features"]) != FEATURES:
        raise ValueError("Saved features do not match.")

    n_numeric = int(saved["numeric_columns"])

    if n_numeric != len(NUMERIC):
        raise ValueError("Numerical column count mismatch.")

    cleaned = clean_inputs(bookings)

    matrix = np.asarray(
        saved["preprocessor"].transform(cleaned),
        dtype=float,
    ).copy()

    if matrix.shape != (
        len(bookings),
        len(saved["feature_names"]),
    ):
        raise ValueError("Unexpected matrix shape.")

    # Apply the SAME weighting fitted on training data.
    matrix[:, :n_numeric] *= saved["numeric_factor"]
    matrix[:, n_numeric:] *= saved["categorical_factor"]

    if not np.isfinite(matrix).all():
        raise ValueError("Non-finite transformed values.")

    return matrix


def main():

    df, _ = prepare_common_data(DATA)

    if df.shape[1] != 31:
        raise ValueError("Expected 31 original columns.")

    parts = get_splits(df)

    cleaned = {
        name: clean_inputs(frame)
        for name, frame in parts.items()
    }

    # IMPORTANT: Fit on training data ONLY.
    preprocessor = build_preprocessor()

    raw = {
        "train": preprocessor.fit_transform(
            cleaned["train"]
        )
    }

    # Validation and test use the already-fitted
    # transformations. Neither is used to fit.
    for name in ["validation", "test"]:
        raw[name] = preprocessor.transform(
            cleaned[name]
        )

    feature_names = preprocessor.get_feature_names_out()
    n_numeric = len(NUMERIC)

    # Expected squared Euclidean distance between
    # two independently sampled training rows:
    #
    # 2 * sum(population variance of each column)
    #
    # Calculate separately for the numerical and
    # categorical parts of the training matrix.
    train_matrix = np.asarray(
        raw["train"],
        dtype=float,
    )

    numeric_distance = float(
        2 * np.var(
            train_matrix[:, :n_numeric],
            axis=0,
        ).sum()
    )

    categorical_distance = float(
        2 * np.var(
            train_matrix[:, n_numeric:],
            axis=0,
        ).sum()
    )

    if numeric_distance <= 0 or categorical_distance <= 0:
        raise ValueError(
            "A feature block has zero variance."
        )

    # Choose multipliers so each block contributes
    # 50% of expected squared training-pair distance.
    numeric_factor = float(
        np.sqrt(NUMERICAL_SHARE / numeric_distance)
    )

    categorical_factor = float(
        np.sqrt(
            (1 - NUMERICAL_SHARE) / categorical_distance
        )
    )

    weighted = {}

    for name, matrix in raw.items():
        matrix = np.asarray(
            matrix,
            dtype=float,
        ).copy()

        matrix[:, :n_numeric] *= numeric_factor
        matrix[:, n_numeric:] *= categorical_factor

        if (
            matrix.shape[0] != len(parts[name])
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(
                f"Invalid transformed matrix: {name}"
            )

        weighted[name] = matrix

    expected_numeric = numeric_distance * numeric_factor**2
    expected_categorical = (
        categorical_distance * categorical_factor**2
    )

    assert np.isclose(expected_numeric, 0.50)
    assert np.isclose(expected_categorical, 0.50)

    # =================================================
    # BLOCK 6: Save processed matrices and metadata
    # =================================================

    OUT.mkdir(parents=True, exist_ok=True)

    # Save all three matrices and original source IDs.
    np.savez_compressed(
        OUT / "core_7features_50_50.npz",
        X_train=weighted["train"],
        X_validation=weighted["validation"],
        X_test=weighted["test"],
        train_row_ids=parts["train"].index.to_numpy(),
        validation_row_ids=parts["validation"].index.to_numpy(),
        test_row_ids=parts["test"].index.to_numpy(),
    )

    # Save the meaning of each transformed column.
    pd.DataFrame({
        "column": np.arange(len(feature_names)),
        "feature_name": feature_names,
        "block": (
            ["numerical"] * n_numeric
            + ["categorical"] * (
                len(feature_names) - n_numeric
            )
        ),
    }).to_csv(
        OUT / "feature_names.csv",
        index=False,
    )

    # Save the fitted transformer for future reuse.
    # For new bookings: clean inputs, transform, then
    # apply the saved numerical/categorical multipliers.
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "features": FEATURES,
            "numeric_columns": n_numeric,
            "numeric_factor": numeric_factor,
            "categorical_factor": categorical_factor,
            "feature_names": list(feature_names),
        },
        OUT / "fitted_preprocessor.joblib",
    )

    # Record preprocessing decisions and diagnostics.
    # Verify the saved model reproduces original vectors.
    for name in ("train", "validation", "test"):

        positions = list(range(min(3, len(parts[name]))))

        # Include a missing-Children example when available.
        missing = np.flatnonzero(
            parts[name]["Children"].isna().to_numpy()
        )

        if missing.size:
            positions.append(int(missing[0]))

        positions = sorted(set(positions))

        reloaded = transform_with_saved_preprocessor(
            parts[name].iloc[positions]
        )

        np.testing.assert_allclose(
            reloaded,
            weighted[name][positions],
            rtol=0,
            atol=1e-12,
        )

    print(
        "Save/reload check: identical feature vectors "
        "(tolerance 1e-12)."
    )

    summary = {
        "features": FEATURES,
        "shapes": {
            name: list(matrix.shape)
            for name, matrix in weighted.items()
        },
        "transformed_features": len(feature_names),
        "training_imputation_medians_for_adults_children": (
            preprocessor
            .named_transformers_["count"]
            .named_steps["impute"]
            .statistics_.tolist()
        ),
        "unweighted_expected_squared_distance": {
            "numerical": numeric_distance,
            "categorical": categorical_distance,
        },
        "multipliers": {
            "numerical": numeric_factor,
            "categorical": categorical_factor,
        },
        "weighted_expected_squared_distance": {
            "numerical": expected_numeric,
            "categorical": expected_categorical,
        },
    }

    (
        OUT / "preprocessing_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # =================================================
    # BLOCK 7: Print final validation checks
    # =================================================

    print("\nSeven baseline features:")
    print(FEATURES)

    print("\nTransformed matrix sizes:")
    for name, matrix in weighted.items():
        print(
            f"{name}: {matrix.shape[0]:,} rows "
            f"x {matrix.shape[1]} columns"
        )

    print(
        "\nImputation medians [Adults, Children]:",
        summary[
            "training_imputation_medians_for_adults_children"
        ],
    )

    print(
        "\nUnweighted expected squared distance:"
        f"\n  Numerical: {numeric_distance:.3f}"
        f"\n  Categorical: {categorical_distance:.3f}"
    )

    print(
        "\nBlock multipliers:"
        f"\n  Numerical: {numeric_factor:.4f}"
        f"\n  Categorical: {categorical_factor:.4f}"
    )

    print(
        "\nWeighted expected squared distance:"
        f"\n  Numerical: {expected_numeric:.3f}"
        f"\n  Categorical: {expected_categorical:.3f}"
    )

    print("\nAll matrices contain finite values.")
    print("No rows were deleted.")
    print("Saved outputs:", OUT.resolve())
    print("No K-Means model was trained.")


if __name__ == "__main__":
    main()
