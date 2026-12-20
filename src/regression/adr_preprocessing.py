"""ADR regression: final data split, preprocessing and validation.

Run: python adr_preprocessing.py
Existing outputs are protected. Use --verify to check existing artifacts.
Shared common_preprocessing.py and data/raw/H2.csv must remain in the project.
"""
import argparse  # Command-line options.
from pathlib import Path  # Portable project paths.
import joblib  # Save and load fitted preprocessing objects.
from sklearn.model_selection import GroupShuffleSplit  # Duplicate-safe splitting.
from common_preprocessing import prepare_common_data  # Shared team function.

# Import the required libraries.
import numpy as np
import pandas as pd

# Import scikit-learn preprocessing tools.
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer


# Define the numerical features that need imputation and scaling.
NUMERICAL_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled"
]

# Define the binary feature that will remain unchanged.
BINARY_FEATURES = [
    "IsRepeatedGuest"
]

# Define the categorical features that will use One-Hot Encoding.
CATEGORICAL_FEATURES = [
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "Agent",
    "CustomerType"
]

# Define the month feature that will use Cyclical Encoding.
CYCLICAL_FEATURES = [
    "ArrivalDateMonth"
]

# Combine all selected features into one list.
FEATURES = (
    NUMERICAL_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
    + CYCLICAL_FEATURES
)

# Define the target variable for ADR regression.
TARGET = "ADR"


# Clean unnecessary spaces from categorical values.
def clean_categorical_values(values):
    # Convert the input into a two-dimensional object array.
    values = np.asarray(values, dtype=object)

    # Remove leading and trailing spaces from every value.
    cleaned_values = np.array(
        [[str(value).strip() for value in row] for row in values],
        dtype=object
    )

    # Return the cleaned categorical values.
    return cleaned_values


# Convert month names into numerical values using a fixed mapping.
def encode_month_cyclically(values):
    # Define the mapping between month names and month numbers.
    month_mapping = {
        "january": 1,
        "february": 2,
        "march": 3,
        "april": 4,
        "may": 5,
        "june": 6,
        "july": 7,
        "august": 8,
        "september": 9,
        "october": 10,
        "november": 11,
        "december": 12
    }

    # Convert the input into a two-dimensional object array.
    values = np.asarray(values, dtype=object)

    # Convert month names into their corresponding numbers.
    month_numbers = []

    # Process each month value.
    for row in values:
        # Remove extra spaces and ignore letter capitalization.
        month_name = str(row[0]).strip().lower()

        # Check whether the month exists in the mapping.
        if month_name not in month_mapping:
            raise ValueError(f"Unknown month value: {month_name}")

        # Store the numerical month value.
        month_numbers.append(month_mapping[month_name])

    # Convert the month numbers into a NumPy array.
    month_numbers = np.array(month_numbers, dtype=float)

    # Calculate the angle representing each month on a circle.
    angles = 2 * np.pi * (month_numbers - 1) / 12

    # Calculate the sine representation of each month.
    month_sin = np.sin(angles)

    # Calculate the cosine representation of each month.
    month_cos = np.cos(angles)

    # Combine sine and cosine into two output columns.
    return np.column_stack((month_sin, month_cos))



# Paths are relative to the project, not the terminal's current directory.
ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "raw" / "H2.csv"
OUTPUT_DIR = ROOT / "outputs"
FINAL_DIR = OUTPUT_DIR / "ADR_Final"
SPLIT_PATH = OUTPUT_DIR / "Regression_Split_Indices.csv"
FINAL_SPLIT_PATH = FINAL_DIR / "ADR_Final_Split_Indices.csv"
RANDOM_STATE = 42  # Fixed seed for reproducible splits.
INDEX_COLUMN = "Original_Row_Index"
EXCLUDED_ROW_INDEX = 8455
EXPECTED_EXTREME_ADR = 5400.0
EXPECTED_COUNTS = {"train": 55424, "validation": 11934, "test": 11972}


def build_adr_preprocessor():
    """Create a fresh, unfitted transformer for every model or CV fold."""
    numerical = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),  # Fill missing numbers.
        ("scaler", StandardScaler()),  # Learn mean and standard deviation.
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("cleaner", FunctionTransformer(clean_categorical_values)),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    cyclical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", FunctionTransformer(encode_month_cyclically)),
    ])
    return ColumnTransformer([
        ("numerical", numerical, NUMERICAL_FEATURES),
        ("binary", "passthrough", BINARY_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("cyclical", cyclical, CYCLICAL_FEATURES),
    ], remainder="drop")


def load_source():
    """Load the shared H2 dataset without changing its original rows."""
    df, _ = prepare_common_data(CSV_PATH)
    if df.shape != (79330, 31) or not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("Unexpected H2 dataset shape or row indices.")
    return df


def make_split(df):
    """Group identical complete records, then split groups 70/15/15."""
    # All 31 columns (including ADR) identify exact duplicates only.
    # ADR is never an input feature of a regression model.
    groups = pd.util.hash_pandas_object(df, index=False)
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=RANDOM_STATE)
    train, temp = next(first.split(df, groups=groups))
    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=RANDOM_STATE)
    val, test = next(second.split(df.iloc[temp], groups=groups.iloc[temp]))
    # Local positions in the temporary set must map back to original rows.
    labels = np.empty(len(df), dtype=object)
    labels[train], labels[temp[val]], labels[temp[test]] = "train", "validation", "test"
    table = pd.DataFrame({"row_index": df.index, "group_id": groups.to_numpy(), "split": labels})
    verify_split(df, table)
    return table


def verify_split(df, table):
    """Check complete membership, exact-record groups and original sizes."""
    assert table["row_index"].tolist() == df.index.tolist(), "Incorrect row identity/order."
    assert table["split"].value_counts().to_dict() == EXPECTED_COUNTS, "Unexpected split sizes."
    assert table["group_id"].notna().all()
    # Recompute the original full-record hashes, not hashes of X.
    expected = pd.util.hash_pandas_object(df, index=False).to_numpy()
    assert np.array_equal(table["group_id"].to_numpy(), expected), "Group hashes differ."
    assert table.groupby("group_id")["split"].nunique().max() == 1, "Duplicate group overlap."


def final_split(df, table):
    """Exclude exactly the approved extreme training record."""
    verify_split(df, table)
    assert table.loc[table["row_index"].eq(EXCLUDED_ROW_INDEX), "split"].item() == "train"
    assert df.loc[EXCLUDED_ROW_INDEX, TARGET] == EXPECTED_EXTREME_ADR
    result = table.copy()
    result["included"] = result["row_index"].ne(EXCLUDED_ROW_INDEX)
    result["exclusion_reason"] = np.where(result["included"], "", "Extreme training ADR of 5400")
    return result


def load_final_split(df):
    """Validate the saved split before using any partition."""
    table = pd.read_csv(FINAL_SPLIT_PATH)
    expected = final_split(df, table[["row_index", "group_id", "split"]])
    included = table["included"].astype(str).str.lower().map({"true": True, "false": False})
    assert included.notna().all() and included.equals(expected["included"])
    return expected


def get_partition(df, split, name):
    """Return original features, target and groups in the frozen row order."""
    rows = split.loc[split["split"].eq(name) & split["included"]]
    X = df.loc[rows["row_index"], FEATURES].copy()
    y = df.loc[rows["row_index"], TARGET].to_numpy(dtype=float)
    # Convert pandas NA to NumPy NaN so sklearn imputers work consistently.
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].astype(object).where(X[column].notna(), np.nan)
    assert np.isfinite(y).all() and (y >= 0).all()
    return X, y, rows["group_id"].to_numpy()


def processed_feature_names(preprocessor):
    """Rebuild the exact feature names used by the saved baseline models."""
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    return (
        [f"numerical__{c}" for c in NUMERICAL_FEATURES]
        + [f"binary__{c}" for c in BINARY_FEATURES]
        + [f"categorical__{c}" for c in encoder.get_feature_names_out(CATEGORICAL_FEATURES)]
        + ["cyclical__ArrivalDateMonth_sin", "cyclical__ArrivalDateMonth_cos"]
    )


def dense(matrix):
    """Convert sparse one-hot output to an ordinary numeric array."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def processed_path(name):
    return FINAL_DIR / f"ADR_{name.capitalize()}_Processed.csv.gz"


def read_processed(name):
    """Read a saved processed partition without row IDs or ADR as inputs."""
    table = pd.read_csv(processed_path(name))
    X = table.drop(columns=[INDEX_COLUMN, TARGET])
    y = table[TARGET].to_numpy(dtype=float)
    assert table[INDEX_COLUMN].is_unique and X.shape[1] == 390
    assert np.isfinite(X.to_numpy()).all() and np.isfinite(y).all() and (y >= 0).all()
    return X, y, table[INDEX_COLUMN].to_numpy()


def verify_processed(names=("train", "validation", "test")):
    """Compare saved matrices against the fitted pipeline; never refit."""
    df = load_source()
    split = load_final_split(df)
    preprocessor = joblib.load(FINAL_DIR / "ADR_Preprocessor.joblib")
    columns = processed_feature_names(preprocessor)
    assert len(columns) == len(set(columns)) == 390
    for name in names:
        X, y, _ = get_partition(df, split, name)
        saved_X, saved_y, ids = read_processed(name)
        assert np.array_equal(ids, X.index.to_numpy())
        assert np.allclose(saved_y, y, rtol=0, atol=1e-9)
        assert list(saved_X.columns) == columns
        assert np.allclose(saved_X.to_numpy(), dense(preprocessor.transform(X)), rtol=0, atol=1e-9)
        print(f"{name}: {saved_X.shape}, membership, targets and transformations verified.")
    print("ALL FINAL DATA CHECKS PASSED. No refit or model evaluation.")


def save_validation_report():
    """Recreate the original 43 data-quality checks without fitting."""
    path = FINAL_DIR / "ADR_Final_Validation_Report.csv"
    if path.exists():  # Protect the original report.
        print(f"Existing report preserved: {path.name}")
        return
    df = load_source()  # Read the shared raw dataset.
    original = pd.read_csv(SPLIT_PATH)  # Frozen 70/15/15 assignment.
    saved_split = pd.read_csv(FINAL_SPLIT_PATH)  # Final training exclusion.
    split = load_final_split(df)  # Also validates full-record group hashes.
    preprocessor = joblib.load(FINAL_DIR / "ADR_Preprocessor.joblib")
    datasets = {name: pd.read_csv(processed_path(name)) for name in EXPECTED_COUNTS}
    train, validation, test = (datasets[name] for name in EXPECTED_COUNTS)
    checks = []  # Record actual Boolean results, not predetermined passes.

    def check(description, condition):
        passed = bool(condition)
        checks.append((description, passed))
        if not passed:
            raise ValueError(f"Validation failed: {description}")

    check("Original dataset contains 79330 rows", len(df) == 79330)
    for name, label, count in (("train", "Training", 55423),
                               ("validation", "Validation", 11934), ("test", "Test", 11972)):
        check(f"{label} contains {count} rows", len(datasets[name]) == count)
    check("Original split assignments preserved", original.equals(saved_split[original.columns]))
    check("Only row 8455 excluded", split.loc[~split["included"], "row_index"].tolist() == [EXCLUDED_ROW_INDEX])
    check("Excluded row belongs to training", original.loc[original["row_index"].eq(EXCLUDED_ROW_INDEX), "split"].tolist() == ["train"])
    check("Excluded row has ADR 5400", np.isclose(df.loc[EXCLUDED_ROW_INDEX, TARGET], EXPECTED_EXTREME_ADR))
    check("Maximum training ADR is 510", np.isclose(train[TARGET].max(), 510.0))
    columns = [c for c in train.columns if c not in (INDEX_COLUMN, TARGET)]
    check("Original feature count is 19", len(FEATURES) == 19)
    check("Processed feature count is 390", len(columns) == 390)
    check("Identical columns across all datasets", train.columns.equals(validation.columns) and train.columns.equals(test.columns))
    check("Preprocessor expects 19 input features", preprocessor.n_features_in_ == len(FEATURES))
    check("Preprocessor input feature names match", list(preprocessor.feature_names_in_) == FEATURES)
    assert columns == processed_feature_names(preprocessor), "Processed feature names/order differ."

    for name, data in datasets.items():
        X, y, _ = get_partition(df, split, name)
        check(f"{name}: correct row indices and order", data[INDEX_COLUMN].tolist() == X.index.tolist())
        check(f"{name}: unique row identifiers", data[INDEX_COLUMN].is_unique)
        check(f"{name}: all features are numerical", all(pd.api.types.is_numeric_dtype(data[c]) for c in columns))
        check(f"{name}: no missing values", not data.isna().any().any())
        check(f"{name}: no infinite values", np.isfinite(data.to_numpy(dtype=float)).all())
        check(f"{name}: original ADR values preserved", np.allclose(data[TARGET], y, rtol=0, atol=1e-10))
        regenerated = dense(preprocessor.transform(X))  # Transform only; never fit.
        saved = data[columns].to_numpy(dtype=float)
        check(f"{name}: transformed dimensions match", regenerated.shape == saved.shape)
        check(f"{name}: saved features match preprocessor output", np.allclose(regenerated, saved, rtol=1e-9, atol=1e-10))

    a, b, c = (set(datasets[name][INDEX_COLUMN]) for name in EXPECTED_COUNTS)
    check("No training-validation row overlap", a.isdisjoint(b))
    check("No training-test row overlap", a.isdisjoint(c))
    check("No validation-test row overlap", b.isdisjoint(c))
    check("No duplicate group overlap between splits", split.groupby("group_id")["split"].nunique().max() == 1)
    check("All original rows retained except row 8455", a | b | c == set(df.index) - {EXCLUDED_ROW_INDEX})
    pd.DataFrame(checks, columns=["Validation_Check", "Passed"]).to_csv(path, index=False)
    print(f"{path.name}: {len(checks)}/{len(checks)} checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify existing data only.")
    args = parser.parse_args()
    if args.verify:
        verify_processed()
        return
    # Refuse to overwrite existing final artifacts or mix old and new models.
    if FINAL_DIR.exists() and any(FINAL_DIR.iterdir()):
        raise FileExistsError("ADR_Final already contains results. Use --verify; keep the originals.")
    df = load_source()
    # Keep an existing frozen split if it passes the original split protocol.
    table = make_split(df)
    if SPLIT_PATH.exists():
        saved = pd.read_csv(SPLIT_PATH)
        verify_split(df, saved)
        pd.testing.assert_frame_equal(saved, table, check_dtype=False)
        table = saved
    else:
        OUTPUT_DIR.mkdir(exist_ok=True)
        table.to_csv(SPLIT_PATH, index=False)
    split = final_split(df, table)
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train, _ = get_partition(df, split, "train")
    preprocessor = build_adr_preprocessor()
    preprocessor.fit(X_train)  # Fit on the 55,423 retained training rows only.
    columns = processed_feature_names(preprocessor)
    assert len(columns) == 390
    # Validation and test are transformed but never used to learn parameters.
    for name in EXPECTED_COUNTS:
        X, y, _ = get_partition(df, split, name)
        values = dense(preprocessor.transform(X))
        assert np.isfinite(values).all()
        result = pd.DataFrame(values, columns=columns)
        result.insert(0, INDEX_COLUMN, X.index.to_numpy())
        result[TARGET] = y  # Preserve original ADR units.
        result.to_csv(processed_path(name), index=False, compression="gzip")
        print(f"{name}: {result.shape}")
    split.to_csv(FINAL_SPLIT_PATH, index=False)
    joblib.dump(preprocessor, FINAL_DIR / "ADR_Preprocessor.joblib")
    verify_processed()


if __name__ == "__main__":
    # Import by its module name so pickled custom transformers remain loadable.
    from adr_preprocessing import main
    main()