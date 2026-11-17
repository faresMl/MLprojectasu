
"""CSE382 clustering EDA — review ALL 31 H2 columns before selecting features.
Run from project root (beside common_preprocessing.py): python clustering_eda_final.py
No feature fitting, scaling, PCA, or clustering is performed here.
"""

# BLOCK 1 — Load shared preprocessing and check the original data.
# Your team's prepare_common_data() supplies the 31-column frame and audit flags.
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save charts without needing an open desktop window.
import matplotlib.pyplot as plt
from common_preprocessing import prepare_common_data

DATA = "data/raw/H2.csv"
OUT = Path("outputs/clustering_eda_chronological")
OUT.mkdir(parents=True, exist_ok=True)
df, flags = prepare_common_data(DATA)
if df.shape[1] != 31 or not df.index.is_unique:
    raise ValueError("Expected 31 source columns and unique row indices.")
print("Original data:", df.shape)

# BLOCK 2 — Load the FINAL chronological split.
# All EDA calculations will use training rows only.

split_path = Path("outputs/clustering/split_indices_FINAL.csv")

if not split_path.is_file():
    raise FileNotFoundError(
        "Run python clustering_split.py first."
    )

assignments = pd.read_csv(split_path)

required = {"source_row", "estimated_booking_date", "split"}
if not required.issubset(assignments.columns):
    raise ValueError("Split CSV is missing required columns.")

if (
    len(assignments) != len(df)
    or not assignments["source_row"].is_unique
    or set(assignments["source_row"]) != set(df.index)
):
    raise ValueError("Split row IDs do not match H2.")

# Align assignments by original source-row index.
assignments = assignments.set_index("source_row").reindex(df.index)
split = assignments["split"].rename("split")

if set(split) != {"train", "validation", "test"}:
    raise ValueError("Unexpected split labels.")

dates = pd.to_datetime(
    assignments["estimated_booking_date"],
    errors="coerce"
)

if dates.isna().any():
    raise ValueError("Invalid estimated booking dates.")

if not (
    dates[split.eq("train")].max()
    < dates[split.eq("validation")].min()
    and dates[split.eq("validation")].max()
    < dates[split.eq("test")].min()
):
    raise ValueError("Chronological split dates overlap.")

train_id = split.index[split.eq("train")]
val_id = split.index[split.eq("validation")]
test_id = split.index[split.eq("test")]

train = df.loc[train_id].copy()

print(
    "Train / validation / test:",
    len(train_id), len(val_id), len(test_id)
)
print("Using final split:", split_path)

# BLOCK 3 — Examine ALL 31 features before making any Keep/Exclude decisions.
# Missing percentage and unique-value counts identify columns needing investigation.
overview = pd.DataFrame({
    "data_type": train.dtypes.astype(str),
    "missing_count": train.isna().sum(),
    "missing_%": 100 * train.isna().mean(),
    "unique_values": train.nunique(dropna=True),
})
overview.to_csv(OUT / "all_31_overview.csv", index_label="feature")
print("Features reviewed:", len(overview))

# BLOCK 4 — Summarize numerical measurements and examine their histograms.
# These include some post-booking columns for AUDITING only, not model selection.
# IQR outliers are indicators, not automatic reasons to delete bookings.
numeric = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
nums = train[numeric].apply(pd.to_numeric, errors="coerce")
num_report = nums.describe().T
num_report["missing_%"] = 100 * nums.isna().mean()
num_report["zero_%"] = 100 * nums.eq(0).mean()
num_report["skew"] = nums.skew()
q1, q3 = nums.quantile(.25), nums.quantile(.75)
iqr = q3 - q1
outlier_rate = 100 * (nums.lt(q1 - 1.5 * iqr) | nums.gt(q3 + 1.5 * iqr)).mean()
num_report["IQR_outlier_%"] = outlier_rate.where(iqr > 0)
num_report.to_csv(OUT / "numerical_summary.csv")
fig, axes = plt.subplots(4, 4, figsize=(14, 11))
for ax, name in zip(axes.flat, numeric):
    ax.hist(nums[name].dropna(), bins=30)
    ax.set_title(name, fontsize=9)
for ax in list(axes.flat)[len(numeric):]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "numerical_histograms.png", dpi=120)
plt.close(fig)

# BLOCK 5 — Analyze categorical fields, binary codes and identifiers.
# Treat Agent/Company and calendar numbers as CATEGORIES, not distances.
# Count every level for all remaining non-date columns; chart six key columns.
categories = [c for c in train if c not in numeric + ["ReservationStatusDate"]]
cat_rows = []
for name in categories:
    counts = train[name].astype("string").fillna("MISSING").value_counts()
    counts.rename_axis("category").to_csv(OUT / f"counts_{name}.csv", header=["count"])
    cat_rows.append({"feature": name, "levels": len(counts),
                     "top_level_%": 100 * counts.iloc[0] / len(train),
                     "rare_levels_<1%": int((counts < len(train) * .01).sum())})
pd.DataFrame(cat_rows).to_csv(OUT / "categorical_summary.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, name in zip(axes.flat, ["Meal", "MarketSegment", "DistributionChannel",
                                "ReservedRoomType", "Country", "DepositType"]):
    train[name].astype("string").fillna("MISSING").value_counts().head(8).plot.bar(ax=ax)
    ax.set_title(name)
    ax.tick_params(axis="x", labelrotation=45)
fig.tight_layout()
fig.savefig(OUT / "categorical_charts.png", dpi=120)
plt.close(fig)

# BLOCK 6 — Check whether useful numerical booking characteristics overlap.
# Exclude known later-event fields from correlation-based feature discussions.
# Strong correlation does not automatically mean a feature must be removed.
candidates = [c for c in numeric if c not in
              ["BookingChanges", "DaysInWaitingList", "ADR", "TotalOfSpecialRequests"]]
corr = nums[candidates].corr(method="spearman")
corr.to_csv(OUT / "candidate_correlations.csv")
fig, ax = plt.subplots(figsize=(9, 7))
plot = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(candidates)), labels=candidates, rotation=90)
ax.set_yticks(range(len(candidates)), labels=candidates)
fig.colorbar(plot, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "correlation_heatmap.png", dpi=120)
plt.close(fig)
pd.crosstab(train["MarketSegment"], train["DistributionChannel"]).to_csv(
    OUT / "market_vs_channel.csv")


# =====================================================
# BLOCK 6B: CustomerType vs DepositType
# =====================================================
# Check whether customer type and deposit category
# contain overlapping information.
# This is EDA only; no features are removed.

customer_deposit = pd.crosstab(
    train["CustomerType"],
    train["DepositType"]
)

print("\nCustomerType vs DepositType:")
print(customer_deposit)

customer_deposit.to_csv(
    OUT / "customer_vs_deposit.csv"
)

# Show percentages within each customer type.
customer_deposit_pct = pd.crosstab(
    train["CustomerType"],
    train["DepositType"],
    normalize="index"
) * 100

print("\nPercentages within each CustomerType:")
print(customer_deposit_pct.round(2))

customer_deposit_pct.to_csv(
    OUT / "customer_vs_deposit_percentages.csv"
)


# =====================================================
# BLOCK 6C: Repeated guests vs previous booking history
# =====================================================
# Investigate whether repeat-guest status is related to
# previous cancellations and non-canceled bookings.
# No features are removed during this analysis.

history = train[[
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled"
]].copy()

# Convert historical booking counts into Yes/No indicators.
history["HadPreviousCancellation"] = (
    history["PreviousCancellations"] > 0
)

history["HadPreviousNonCanceled"] = (
    history["PreviousBookingsNotCanceled"] > 0
)

# Compare repeated guests with previous cancellation history.
for col in ["HadPreviousCancellation", "HadPreviousNonCanceled"]:

    counts = pd.crosstab(history["IsRepeatedGuest"], history[col])
    percentages = pd.crosstab(
        history["IsRepeatedGuest"],
        history[col],
        normalize="index"
    ) * 100

    print(f"\nIsRepeatedGuest vs {col}")
    print("Counts:")
    print(counts)
    print("\nPercentages:")
    print(percentages.round(2))

    percentages.to_csv(OUT / f"repeat_vs_{col}.csv")

# Compare average previous booking counts for both guest groups.
summary = history.groupby("IsRepeatedGuest")[
    ["PreviousCancellations", "PreviousBookingsNotCanceled"]
].mean()

print("\nAverage previous bookings by repeat-guest status:")
print(summary.round(2))

summary.to_csv(OUT / "repeat_guest_history_summary.csv")


# =====================================================
# BLOCK 6D: Correlations of the five core numerical features
# =====================================================
# Use only the finalized chronological training data.
# Spearman correlation helps identify monotonic redundancy.
# No features are modified or removed.

core_numeric = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
]

core_corr = train[core_numeric].corr(method="spearman")

print("\nCore numerical Spearman correlations:")
print(core_corr.round(3))

core_corr.to_csv(
    OUT / "core_numerical_spearman.csv"
)



# BLOCK 7 — Audit duplicates and possible invalid guest/stay records.
# We only REPORT these cases; we do not delete rows or change source data.
# Cross-split duplicate overlap is a reason to reconsider the provisional split.
guests = nums[["Adults", "Children", "Babies"]]
nights = nums[["StaysInWeekendNights", "StaysInWeekNights"]]
row_hash = pd.util.hash_pandas_object(df, index=False)
split_overlap = (pd.DataFrame({"key": row_hash, "split": split})
                 .groupby("key")["split"].transform("nunique") > 1)
quality = pd.Series({
    "exact_duplicates_in_train": int(train.duplicated().sum()),
    "rows_with_exact_duplicates_across_splits": int(split_overlap.sum()),
    "missing_guest_count_train": int(guests.isna().any(axis=1).sum()),
    "zero_guests_train": int((guests.notna().all(axis=1) & guests.eq(0).all(axis=1)).sum()),
    "zero_nights_train": int((nights.notna().all(axis=1) & nights.eq(0).all(axis=1)).sum()),
    "negative_guests_or_nights_train": int((guests.lt(0).any(axis=1) |
                                             nights.lt(0).any(axis=1)).sum()),
})
quality.to_csv(OUT / "quality_summary.csv", header=["count"])
if isinstance(flags, pd.DataFrame) and len(flags) == len(df):
    flags.loc[train_id].sum(numeric_only=True).to_csv(OUT / "common_flag_counts.csv", header=["count"])
print("Quality checks:\n" + quality.to_string())

# BLOCK 8 — Check chronological-split feasibility, then prepare review sheet.
# Arrival date minus LeadTime is only an APPROXIMATE booking date in H2.
# No feature is automatically marked Keep: we will justify all 31 choices.
month_numbers = {m: i for i, m in enumerate(calendar.month_name) if m}
arrival = pd.to_datetime(pd.DataFrame({
    "year": pd.to_numeric(train["ArrivalDateYear"], errors="coerce"),
    "month": train["ArrivalDateMonth"].map(month_numbers),
    "day": pd.to_numeric(train["ArrivalDateDayOfMonth"], errors="coerce"),
}), errors="coerce")
booking_date = arrival - pd.to_timedelta(nums["LeadTime"], unit="D")
review = overview.copy()
review["decision"] = "PENDING_REVIEW"
review["reason"] = ""
review["if_kept_preprocessing"] = ""
review.to_csv(OUT / "all_31_feature_review.csv", index_label="feature")
print("Approximate booking dates found:", int(booking_date.notna().sum()))
print("EDA complete. Outputs:", OUT.resolve())
print("No features finalized; no scaling, PCA or K-Means performed.")
