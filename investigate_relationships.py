
# ============================================================
# CSE382 - CITY HOTEL DATA QUALITY INVESTIGATION
# ============================================================
#
# PURPOSE:
# Investigate suspicious patterns discovered during our
# initial exploratory data analysis (EDA).
#
# We want to understand:
# 1. Relationships between zero guests and zero ADR.
# 2. Distribution of exact duplicate records.
# 3. Market segments associated with zero ADR.
# 4. Characteristics of extreme ADR values.
#
# IMPORTANT:
# This script only reads and analyzes data.
# It does NOT delete rows or modify the original H2.csv.
# ============================================================


# pandas is used for reading and analyzing tabular data.
import pandas as pd


# Load the original City Hotel dataset into a DataFrame.
#
# A DataFrame represents data organized into rows and columns.
#
# Each row represents a booking observation.
# Each column represents one recorded booking variable.
df = pd.read_csv("data/raw/H2.csv")


# ============================================================
# PART 1 - INVESTIGATE ZERO-GUEST BOOKINGS
# ============================================================

# The dataset provides three separate guest-count columns:
# Adults, Children, and Babies.
#
# To identify bookings containing zero guests, we must
# calculate the total number of guests for each booking.
#
# Mathematically:
#
# TotalGuests = Adults + Children + Babies
#
# axis=1 means perform the summation horizontally,
# across the columns of each row.
#
# min_count=3 means all three guest values must be
# present before calculating a valid total.
#
# This is important because Children contains 4 missing
# values. We do not want to accidentally treat a missing
# guest count as zero.

guests = df[["Adults", "Children", "Babies"]].sum(
    axis=1,
    min_count=3
)


# Identify rows where the total number of guests is zero.
#
# .eq(0) is equivalent to:
#
# guests == 0
#
# The result is a Boolean Series:
# True  -> booking has zero guests
# False -> booking has guests, or the total is missing.

zero_guests = guests.eq(0)


# Identify rows where ADR equals zero.
#
# ADR = Average Daily Rate.
#
# Again, the result contains True/False values.

zero_adr = df["ADR"].eq(0)


print("=== ZERO GUEST ANALYSIS ===")


# In pandas, summing Boolean values counts True values,
# because True is treated as 1 and False as 0.

print("Zero guests:", zero_guests.sum())


# The & operator performs element-wise logical AND.
#
# A row will be counted only when:
#
# TotalGuests == 0 AND ADR == 0
#
# This helps determine whether zero-guest bookings
# are associated with zero room rates.

print(
    "Zero guests AND zero ADR:",
    (zero_guests & zero_adr).sum()
)


# Count bookings that have zero guests but positive ADR.
#
# If these records exist, they deserve investigation:
# the dataset indicates a positive room rate but no guests.

print(
    "Zero guests BUT positive ADR:",
    (zero_guests & (df["ADR"] > 0)).sum()
)


# Examine which market segments contain zero-guest bookings.
#
# .loc[rows, column] selects particular records and columns.
#
# Here:
# rows    -> only zero-guest bookings
# column  -> MarketSegment
#
# .value_counts() counts occurrences of each category.

print("\nMarket segments:")

print(
    df.loc[zero_guests, "MarketSegment"]
    .value_counts()
)


# ============================================================
# PART 2 - INVESTIGATE EXACT DUPLICATE ROWS
# ============================================================

print("\n=== DUPLICATE ANALYSIS ===")


# .duplicated() checks whether a complete row is identical
# to a previously encountered row.
#
# By default, keep="first":
#
# First occurrence -> False
# Subsequent identical occurrences -> True
#
# It compares all 31 columns.
#
# IMPORTANT:
# Identical rows do not necessarily represent erroneous
# bookings because the dataset lacks a unique booking ID.

duplicates = df.duplicated()


# Calculate the original cancellation rate.
#
# IsCanceled is binary:
# 1 = canceled
# 0 = not canceled
#
# For binary variables, the arithmetic mean gives the
# proportion of observations equal to 1.
#
# Example:
# [1, 0, 1, 0] -> mean = 0.5 -> 50% canceled.

print("Original cancellation rate:")
print(df["IsCanceled"].mean())


# Calculate the cancellation rate after hypothetically
# removing all identical complete rows.
#
# .drop_duplicates() returns a new DataFrame.
# It does NOT change our original df unless assigned
# back to df or used with an in-place operation.
#
# This is only a comparison, NOT a cleaning decision.

print("\nCancellation rate after deduplication:")

print(
    df.drop_duplicates()["IsCanceled"].mean()
)


# Examine which market segments contain the additional
# repeated rows.
#
# This helps us understand whether duplicates are
# concentrated in particular booking categories.

print("\nMarket segments among extra duplicate rows:")

print(
    df.loc[duplicates, "MarketSegment"]
    .value_counts()
)


# ============================================================
# PART 3 - INVESTIGATE ZERO ADR BY MARKET SEGMENT
# ============================================================

print("\n=== ZERO ADR ANALYSIS ===")


# Select bookings whose ADR equals zero.
#
# Then count how many belong to each market segment.
#
# This helps us determine whether zero ADR is concentrated
# in specific booking channels or customer groups.
#
# We still cannot conclude that zero ADR is invalid.

print(
    df.loc[zero_adr, "MarketSegment"]
    .value_counts()
)


# ============================================================
# PART 4 - INVESTIGATE EXTREME ADR VALUES
# ============================================================

print("\n=== EXTREME ADR ===")


# Select observations with ADR greater than 500.
#
# Earlier EDA showed only 2 records above this threshold.
#
# We inspect other booking attributes associated with
# those records to understand their context.
#
# IMPORTANT:
# 500 is an investigation threshold, not a statistically
# justified cleaning cutoff.
#
# We must not remove these records automatically.

print(
    df.loc[
        df["ADR"] > 500,
        [
            "ADR",
            "IsCanceled",
            "Adults",
            "Children",
            "Babies",
            "MarketSegment",
            "DepositType",
            "ReservedRoomType",
        ],
    ].to_string(index=False)
)


# ============================================================
# END OF INVESTIGATION
# ============================================================

print("\nInvestigation completed.")

# The original CSV remains unchanged.
