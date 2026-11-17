"""
CSE382 H2 Clustering - Chronological Data Split

Purpose:
- Create train, validation, and test partitions.
- Keep bookings from the same estimated date together.
- Check for exact duplicate records across partitions.
- Save reproducible split assignments.

No rows are deleted and no clustering model is trained.
"""

from pathlib import Path
import calendar
import pandas as pd

from common_preprocessing import prepare_common_data


# =====================================================
# BLOCK 1: File paths and date boundaries
# =====================================================

DATA_PATH = Path("data/raw/H2.csv")

OUTPUT_PATH = Path(
    "outputs/clustering/split_indices_FINAL.csv"
)

# Approximate 70% training, 15% validation, 15% testing.
TRAIN_END = pd.Timestamp("2016-11-10")
VALIDATION_END = pd.Timestamp("2017-02-02")

# Used only to audit repeated feature patterns.
CORE_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "MarketSegment",
    "ReservedRoomType",
]


def main():

    # =================================================
    # BLOCK 2: Load H2 using shared preprocessing
    # =================================================

    df, flags = prepare_common_data(DATA_PATH)

    if df.shape[1] != 31:
        raise ValueError("Expected 31 original H2 columns.")

    if not df.index.is_unique:
        raise ValueError("Source row indices are not unique.")

    print("\nOriginal dataset:", df.shape)

    # =================================================
    # BLOCK 3: Estimate booking creation dates
    # =================================================

    # Convert month names such as "July" to month numbers.
    month_numbers = {
        name: number
        for number, name in enumerate(calendar.month_name)
        if name
    }

    arrival_date = pd.to_datetime(
        pd.DataFrame({
            "year": pd.to_numeric(
                df["ArrivalDateYear"],
                errors="coerce"
            ),
            "month": (
                df["ArrivalDateMonth"]
                .astype("string")
                .str.strip()
                .str.title()
                .map(month_numbers)
            ),
            "day": pd.to_numeric(
                df["ArrivalDateDayOfMonth"],
                errors="coerce"
            ),
        }),
        errors="coerce"
    )

    lead_time = pd.to_numeric(
        df["LeadTime"],
        errors="coerce"
    )

    if (
        arrival_date.isna().any()
        or lead_time.isna().any()
        or (lead_time < 0).any()
    ):
        raise ValueError(
            "Invalid arrival date or lead time found."
        )

    # Estimated booking date = arrival date - lead time.
    booking_date = arrival_date - pd.to_timedelta(
        lead_time,
        unit="D"
    )

    if booking_date.isna().any():
        raise ValueError(
            "Some booking dates could not be calculated."
        )

    # =================================================
    # BLOCK 4: Assign chronological splits
    # =================================================

    # Start by assigning every record to test.
    split = pd.Series(
        "test",
        index=df.index,
        name="split"
    )

    # Earlier bookings belong to training.
    split.loc[
        booking_date <= TRAIN_END
    ] = "train"

    # Middle-period bookings belong to validation.
    split.loc[
        (booking_date > TRAIN_END)
        & (booking_date <= VALIDATION_END)
    ] = "validation"

    # Remaining later bookings stay in test.

    # =================================================
    # BLOCK 5: Validate the split
    # =================================================

    counts = split.value_counts()

    if (
        set(counts.index)
        != {"train", "validation", "test"}
        or counts.sum() != len(df)
    ):
        raise AssertionError(
            "Split does not cover all original records."
        )

    # Confirm that a booking date belongs to only one split.
    date_split_counts = (
        pd.crosstab(booking_date, split)
        .gt(0)
        .sum(axis=1)
    )

    if (date_split_counts > 1).any():
        raise AssertionError(
            "A booking date crosses multiple splits."
        )

    # Check whether identical complete records cross splits.
    full_row_hash = pd.util.hash_pandas_object(
        df,
        index=False
    )

    duplicate_audit = pd.DataFrame({
        "row_hash": full_row_hash,
        "split": split
    })

    cross_split_groups = (
        duplicate_audit
        .groupby("row_hash")["split"]
        .nunique()
        .gt(1)
        .sum()
    )

    if cross_split_groups > 0:
        raise AssertionError(
            "Identical full records cross split boundaries."
        )

    # Audit identical seven-feature booking profiles.
    # These matches are not automatically data leakage.
    core_hash = pd.util.hash_pandas_object(
        df[CORE_FEATURES],
        index=False
    )

    train_profiles = set(
        core_hash[split == "train"]
    )

    validation_matches = int(
        core_hash[split == "validation"]
        .isin(train_profiles)
        .sum()
    )

    test_matches = int(
        core_hash[split == "test"]
        .isin(train_profiles)
        .sum()
    )

    # =================================================
    # BLOCK 6: Save final split assignments
    # =================================================

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = pd.DataFrame({
        "source_row": df.index,
        "estimated_booking_date": (
            booking_date.dt.strftime("%Y-%m-%d")
        ),
        "split": split
    })

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # =================================================
    # BLOCK 7: Print results
    # =================================================

    print("\nFinal chronological split:")

    for part in ["train", "validation", "test"]:

        dates = booking_date[split == part]
        count = len(dates)
        percentage = count / len(df) * 100

        print(
            f"{part}: {count:,} rows "
            f"({percentage:.2f}%)"
        )

        print(
            f"  Dates: {dates.min():%Y-%m-%d}"
            f" to {dates.max():%Y-%m-%d}"
        )

    print(
        "\nFull-row duplicate groups crossing splits:",
        int(cross_split_groups)
    )

    print(
        "Validation rows matching train core profiles:",
        validation_matches
    )

    print(
        "Test rows matching train core profiles:",
        test_matches
    )

    print(
        "\nNote: Matching feature profiles are not "
        "automatically duplicate reservations."
    )

    print("\nSaved to:", OUTPUT_PATH)
    print("Original H2.csv was not modified.")
    print("No K-Means training was performed.")


if __name__ == "__main__":
    main()
