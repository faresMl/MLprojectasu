
# ==========================================================
# CSE382 - H2 CITY HOTEL FINAL DATA VALIDATION
# ==========================================================
#
# OBJECTIVE:
# Check the logical integrity of the shared dataset before
# handing it to the regression, classification, and
# clustering teams.
#
# IMPORTANT:
# This program only INSPECTS the dataset.
# It does not delete rows, replace values, or save changes.
# ==========================================================

import calendar
import pandas as pd

# Import the shared preparation function we already tested.
# This converts textual NULL values in Agent and Company
# into genuine pandas missing values.
from src.common.common_preprocessing import prepare_common_data


# Load the in-memory prepared dataset.
df, quality_flags = prepare_common_data()

print("\n========== FINAL DATA VALIDATION ==========")


# ----------------------------------------------------------
# CHECK 1: DATASET SHAPE
# ----------------------------------------------------------

# Verify that no source observations or columns were lost.
print("\n1. DATASET DIMENSIONS")

print("Rows:", len(df))
print("Columns:", len(df.columns))

# Our official dataset should contain 79,330 rows
# and 31 original variables.
assert df.shape == (79330, 31)


# ----------------------------------------------------------
# CHECK 2: BINARY VARIABLES
# ----------------------------------------------------------

print("\n2. INVALID BINARY VALUES")

# These variables represent two possible states:
# IsCanceled: 0 = not canceled, 1 = canceled.
# IsRepeatedGuest: 0 = no, 1 = yes.
binary_columns = [
    "IsCanceled",
    "IsRepeatedGuest"
]

for column in binary_columns:

    # isin([0, 1]) is True for valid binary entries.
    #
    # ~ reverses the condition, selecting invalid values.
    # Missing values also need checking separately.
    invalid = (
        (~df[column].isin([0, 1]))
        | df[column].isna()
    ).sum()

    print(f"{column}: {invalid} invalid values")


# ----------------------------------------------------------
# CHECK 3: NONNEGATIVE NUMERICAL VARIABLES
# ----------------------------------------------------------

print("\n3. NEGATIVE QUANTITIES")

# These columns represent counts or durations.
# Negative values would contradict their usual meaning.
quantity_columns = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

for column in quantity_columns:

    # Compare every value with zero.
    #
    # True means the value is negative.
    # Summing True values counts the affected rows.
    negative_count = (df[column] < 0).sum()

    print(f"{column}: {negative_count}")


# ----------------------------------------------------------
# CHECK 4: VALID ARRIVAL DATES
# ----------------------------------------------------------

print("\n4. ARRIVAL DATE VALIDATION")

# The source stores months as names such as "January".
# Python's calendar module provides the month names.
#
# We build a dictionary:
# January -> 1, February -> 2, ..., December -> 12.
month_mapping = {
    name: number
    for number, name in enumerate(calendar.month_name)
    if name
}

# Remove accidental spaces and normalize month capitalization.
# Example: " january " -> "January".
months = (
    df["ArrivalDateMonth"]
    .astype("string")
    .str.strip()
    .str.title()
)

# Convert month names into their corresponding numbers.
month_numbers = months.map(month_mapping)

# Construct actual dates from the three source columns.
#
# errors="coerce" converts an impossible date into NaT.
#
# Examples:
# 2026-02-15 -> valid
# 2026-02-31 -> NaT
arrival_dates = pd.to_datetime(
    {
        "year": df["ArrivalDateYear"],
        "month": month_numbers,
        "day": df["ArrivalDateDayOfMonth"],
    },
    errors="coerce"
)

# Count dates that could not be constructed.
print("Invalid arrival dates:", arrival_dates.isna().sum())

# The project states that H2 arrivals cover
# July 2015 through August 2017.
#
# Identify dates outside that documented period.
outside_period = (
    arrival_dates.notna()
    & (
        (arrival_dates < pd.Timestamp("2015-07-01"))
        | (arrival_dates > pd.Timestamp("2017-08-31"))
    )
)

print("Dates outside H2 period:", outside_period.sum())


# ----------------------------------------------------------
# CHECK 5: TOTAL STAY DURATION
# ----------------------------------------------------------

print("\n5. STAY DURATION")

# Calculate total booked nights.
#
# This deterministic calculation is used for inspection,
# not for selecting a model's features.
total_nights = (
    df["StaysInWeekendNights"]
    + df["StaysInWeekNights"]
)

# Zero-night bookings may need investigation,
# but are not automatically invalid.
print("Zero-night bookings:", (total_nights == 0).sum())

print("Negative total nights:", (total_nights < 0).sum())


# ----------------------------------------------------------
# CHECK 6: RESERVATION STATUS CONSISTENCY
# ----------------------------------------------------------

print("\n6. RESERVATION STATUS")

# Inspect every recorded final status.
print(df["ReservationStatus"].value_counts(dropna=False))

# Under the source definitions, Check-Out corresponds
# to not canceled, while Canceled and No-Show correspond
# to a canceled outcome.
#
# We flag disagreements between these fields.
#
# These two fields are used ONLY for validation here.
# ReservationStatus must not become a prediction feature.
status_mismatch = (
    (
        df["ReservationStatus"].eq("Check-Out")
        & df["IsCanceled"].ne(0)
    )
    |
    (
        df["ReservationStatus"].isin(["Canceled", "No-Show"])
        & df["IsCanceled"].ne(1)
    )
)

print("Status/target mismatches:", status_mismatch.sum())

# Confirm that final status values belong to the
# categories expected from the source documentation.
valid_statuses = ["Check-Out", "Canceled", "No-Show"]

print(
    "Unknown reservation statuses:",
    (~df["ReservationStatus"].isin(valid_statuses)).sum()
)


# ----------------------------------------------------------
# CHECK 7: FINAL RESERVATION STATUS DATES
# ----------------------------------------------------------

print("\n7. RESERVATION STATUS DATE FORMAT")

# Parse the recorded final status dates.
# Invalid date strings become NaT.
status_dates = pd.to_datetime(
    df["ReservationStatusDate"],
    errors="coerce"
)

print("Invalid/missing status dates:", status_dates.isna().sum())

# IMPORTANT:
# A canceled booking can have a status date BEFORE
# its planned arrival date.
#
# We therefore do not incorrectly classify every
# status date before arrival as invalid.


# ----------------------------------------------------------
# FINAL VERIFICATION
# ----------------------------------------------------------

print("\n========== VALIDATION COMPLETE ==========")

print("Final dataset shape:", df.shape)
print("Original H2.csv has not been modified.")
