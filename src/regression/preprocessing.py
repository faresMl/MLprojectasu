"""ADR regression - preprocessing (single entry point).

Everything here comes from the team's ``adr_preprocessing.py``; this module
only gathers it under the standard package name and adds a small loader.

Prediction point
    ADR is predicted when the reservation is created, so only fields known at
    that moment are inputs (see FEATURES).  Outcome / later-lifecycle fields
    are excluded - see EXCLUDED_FEATURES below for every column and reason.

Split
    Exact duplicate records are grouped (hash of all 31 columns) and split
    70/15/15 with GroupShuffleSplit(random_state=42), so a duplicate never
    appears in two partitions.  One training row with ADR = 5400 is excluded.

Preprocessor (fitted on training data only, inside every pipeline / CV fold)
    numerical  -> median imputation + StandardScaler
    binary     -> passthrough
    categorical-> "Unknown" imputation + cleaning + OneHotEncoder(ignore unknown)
    month      -> cyclical sin/cos encoding

Run:  python -m src.regression.preprocessing      (prints the policy and split sizes)
"""

import src.regression  # noqa: F401  (puts the ADR folder on sys.path)

from adr_preprocessing import (  # noqa: E402  re-exported, unchanged
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CSV_PATH,
    CYCLICAL_FEATURES,
    FEATURES,
    FINAL_DIR,
    NUMERICAL_FEATURES,
    OUTPUT_DIR,
    RANDOM_STATE,
    TARGET,
    build_adr_preprocessor,
    get_partition,
    load_final_split,
    load_source,
)

# Columns that are present in H2.csv but NOT used, with the reason.
EXCLUDED_FEATURES = {  # reasons as written in README_ADR.md
    "IsCanceled": "reservation outcome information",
    "ReservationStatus": "reservation outcome information",
    "ReservationStatusDate": "date of the final reservation status (future information)",
    "AssignedRoomType": "potential post-reservation information",
    "BookingChanges": "post-reservation modifications",
    "DaysInWaitingList": "potential post-reservation information",
    "DepositType": "uncertain availability before price finalization",
    "RequiredCarParkingSpaces": "uncertain availability at prediction time",
    "TotalOfSpecialRequests": "potentially updated after reservation creation",
    "Company": "approximately 95.35% missing values",
    "ArrivalDateWeekNumber": "redundant arrival-date information",
}

__all__ = [
    "BINARY_FEATURES", "CATEGORICAL_FEATURES", "CYCLICAL_FEATURES", "NUMERICAL_FEATURES",
    "FEATURES", "TARGET", "RANDOM_STATE", "EXCLUDED_FEATURES", "build_adr_preprocessor",
    "load_source", "load_final_split", "get_partition", "load_partitions",
]


def load_partitions(names=("train", "validation")):
    """Return {name: (X, y)} for the requested frozen partitions.

    The test partition is only requested by the final evaluation step.
    """
    df = load_source()
    split = load_final_split(df)
    data = {}
    for name in names:
        X, y, _ = get_partition(df, split, name)
        data[name] = (X, y)
    return data


def main():
    print("Target:", TARGET)
    print(f"Input features ({len(FEATURES)}):")
    for group, cols in [("numerical", NUMERICAL_FEATURES), ("binary", BINARY_FEATURES),
                        ("categorical", CATEGORICAL_FEATURES), ("cyclical", CYCLICAL_FEATURES)]:
        print(f"  {group:12s} {cols}")
    print("\nExcluded columns (leakage / policy):")
    for col, reason in EXCLUDED_FEATURES.items():
        print(f"  {col:26s} {reason}")
    data = load_partitions(("train", "validation", "test"))
    print("\nFrozen split (rows):", {k: len(v[0]) for k, v in data.items()})
    X_train, y_train = data["train"]
    pre = build_adr_preprocessor().fit(X_train, y_train)
    print("Processed features after encoding:", pre.transform(X_train.head(5)).shape[1])


if __name__ == "__main__":
    main()