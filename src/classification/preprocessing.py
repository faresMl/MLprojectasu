# ============================================================
# CANCELLATION CLASSIFICATION - FEATURE POLICY & PREPROCESSING
# ============================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.common.common_preprocessing import prepare_common_data


# ============================================================
# 1. PROJECT PATHS & FEATURE POLICY
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "raw" / "H2.csv"
OUT = ROOT / "outputs" / "classification"
ARTIFACTS = ROOT / "artifacts" / "classification"

SEED = 42
TARGET = "IsCanceled"

NUMERIC = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ADR",
]

CATEGORICAL = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
]

FEATURES = NUMERIC + CATEGORICAL
CORE = [c for c in FEATURES if c not in ("ADR", "DepositType")]

EXCLUDED = {
    "IsCanceled": "Target only",
    "ReservationStatus": "Final outcome",
    "ReservationStatusDate": "Final status timing",
    "AssignedRoomType": "Can be assigned later",
    "BookingChanges": "Post-creation changes",
    "DaysInWaitingList": "Potential later processing",
    "Company": "95.35% missing in shared audit; omit for simplicity",
    "CustomerType": "May reflect later updates; conservative exclusion",
    "RequiredCarParkingSpaces": "Request may be updated after creation",
    "TotalOfSpecialRequests": "Request count may change after creation",
}


# ============================================================
# 2. PREPROCESSING TRANSFORMERS
# ============================================================

def normalize_categories(frame):
    """Convert nullable strings and pd.NA into sklearn-compatible strings/NaN."""
    return frame.astype("string").astype(object).where(frame.notna(), np.nan)


def build_preprocessor(features=FEATURES):
    """Build an unfitted ColumnTransformer for the requested booking features."""
    num = [c for c in NUMERIC if c in features]
    cat = [c for c in CATEGORICAL if c in features]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                num,
            ),
            (
                "categorical",
                Pipeline([
                    ("normalize", FunctionTransformer(normalize_categories, validate=False)),
                    ("impute", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                    (
                        "encode",
                        OneHotEncoder(
                            handle_unknown="infrequent_if_exist",
                            min_frequency=20,
                            max_categories=32,
                            sparse_output=False,
                        ),
                    ),
                ]),
                cat,
            ),
        ],
        remainder="drop",
    )


# ============================================================
# 3. DATA LOADING & GROUP-AWARE SPLITTING
# ============================================================

def load_data(csv_path=CSV_PATH):
    """Load H2 data via shared preparation, validate target, and build conservative group IDs."""
    data, flags = prepare_common_data(csv_path)

    absent = set(FEATURES + [TARGET]) - set(data.columns)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")

    if data[TARGET].isna().any() or set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("Expected complete binary IsCanceled labels (0 and 1).")

    X = data[FEATURES].copy()
    y = data[TARGET].astype(int)

    # Group on conservative inputs (not labels, ADR, or DepositType) so identical
    # recorded booking profiles never cross train/validation/test boundaries.
    groups = pd.util.hash_pandas_object(X[CORE], index=False)
    return data, flags, X, y, groups


def split_data(X, y, groups):
    """Create ~60/20/20 StratifiedGroupKFold train/validation/test splits."""
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    development, test = next(outer.split(X, y, groups))

    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train_rel, val_rel = next(
        inner.split(X.iloc[development], y.iloc[development], groups.iloc[development])
    )
    train, val = development[train_rel], development[val_rel]

    parts = [train, val, test]
    assert len(np.unique(np.concatenate(parts))) == len(X)
    for i, a in enumerate(parts):
        assert y.iloc[a].nunique() == 2, "Split must contain both labels"
        for b in parts[i + 1 :]:
            assert not set(groups.iloc[a]) & set(groups.iloc[b]), "Group overlap!"

    return train, val, test


def make_cv_folds(X_train, y_train, groups_train, n_splits=3):
    """Create and verify group-aware stratified cross-validation folds on training data."""
    cv = list(
        StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=SEED
        ).split(X_train, y_train, groups_train)
    )
    for tr_fold, va_fold in cv:
        assert not set(groups_train.iloc[tr_fold]) & set(groups_train.iloc[va_fold])
        assert y_train.iloc[tr_fold].nunique() == y_train.iloc[va_fold].nunique() == 2
    return cv


def load_prepared_splits(csv_path=CSV_PATH, save_split=True):
    """Load dataset, split into train/val/test, build 3-fold CV, and return bundle."""
    data, flags, X, y, groups = load_data(csv_path)
    tr_idx, va_idx, te_idx = split_data(X, y, groups)

    X_train, y_train = X.iloc[tr_idx], y.iloc[tr_idx]
    X_val, y_val = X.iloc[va_idx], y.iloc[va_idx]
    X_test, y_test = X.iloc[te_idx], y.iloc[te_idx]
    groups_train = groups.iloc[tr_idx]
    cv = make_cv_folds(X_train, y_train, groups_train, n_splits=3)

    if save_split:
        OUT.mkdir(parents=True, exist_ok=True)
        split_summary = pd.DataFrame([
            {
                "split": name,
                "rows": len(idx),
                "groups": int(groups.iloc[idx].nunique()),
                "cancellation_rate": float(y.iloc[idx].mean()),
            }
            for name, idx in [("train", tr_idx), ("validation", va_idx), ("test", te_idx)]
        ])
        split_summary.to_csv(OUT / "split_summary.csv", index=False)

        split_rows = pd.DataFrame({
            "row": np.concatenate([tr_idx, va_idx, te_idx]),
            "split": np.repeat(
                ["train", "validation", "test"],
                [len(tr_idx), len(va_idx), len(te_idx)],
            ),
        }).sort_values("row")
        split_rows.to_csv(OUT / "split_rows.csv", index=False)

        policy = {
            "target": TARGET,
            "prediction_point": "Immediately after reservation creation",
            "included": FEATURES,
            "excluded": EXCLUDED,
            "provisional": ["ADR", "DepositType"],
            "group_key": CORE,
            "selection_metric": "validation F1; tie-break ROC-AUC",
            "seed": SEED,
        }
        (OUT / "feature_policy.json").write_text(
            json.dumps(policy, indent=2, default=str), encoding="utf-8"
        )

    return {
        "data": data,
        "flags": flags,
        "X": X,
        "y": y,
        "groups": groups,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "te_idx": te_idx,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "groups_train": groups_train,
        "cv": cv,
    }


# ============================================================
# 4. ENTRY POINT
# ============================================================

def main():
    bundle = load_prepared_splits()
    preprocessor = build_preprocessor()

    X_train_proc = preprocessor.fit_transform(bundle["X_train"])
    X_val_proc = preprocessor.transform(bundle["X_val"])
    X_test_proc = preprocessor.transform(bundle["X_test"])

    for name, mat in [
        ("train", X_train_proc),
        ("validation", X_val_proc),
        ("test", X_test_proc),
    ]:
        assert np.isfinite(mat).all(), f"Non-finite values in {name}"
        print(f"{name}: {mat.shape}")

    print("Classification preprocessing completed successfully.")


if __name__ == "__main__":
    main()