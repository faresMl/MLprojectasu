
import pandas as pd

df = pd.read_csv("data/raw/H2.csv")

# 1. Look for missing values stored as text
print("\n=== AGENT AND COMPANY ===")

placeholders = {"NULL", "NONE", "NAN", "N/A", "NA", "", "?"}

for col in ["Agent", "Company"]:
    values = df[col].astype("string").str.strip()

    text_missing = values.str.upper().isin(placeholders)

    print(f"\n{col}")
    print("Actual missing:", df[col].isna().sum())
    print("Text placeholders:", text_missing.sum())
    print("Most common values:")
    print(values.value_counts(dropna=False).head(10))


# 2. Understand duplicate records
print("\n=== DUPLICATES ===")

print("Exact duplicate rows:", df.duplicated().sum())
print("Unique complete rows:", len(df.drop_duplicates()))

print("\nDuplicates by cancellation status:")
print(
    df.loc[df.duplicated(), "IsCanceled"]
    .value_counts()
)


# 3. Investigate zero ADR
print("\n=== ZERO ADR ===")

zero_adr = df[df["ADR"] == 0]

print("Number of zero ADR records:", len(zero_adr))

print("\nCancellation distribution:")
print(zero_adr["IsCanceled"].value_counts())

print("\nReservation status:")
print(zero_adr["ReservationStatus"].value_counts())


# 4. Investigate extreme ADR
print("\n=== ADR OUTLIERS ===")

print("ADR percentiles:")
print(
    df["ADR"].quantile(
        [0.50, 0.90, 0.95, 0.99, 0.999, 1.00]
    )
)

print("\nADR greater than 500:", (df["ADR"] > 500).sum())
print("ADR greater than 1000:", (df["ADR"] > 1000).sum())

print("\nEight highest ADR records:")
print(
    df.nlargest(8, "ADR")[
        [
            "ADR",
            "IsCanceled",
            "LeadTime",
            "ReservedRoomType",
            "MarketSegment",
            "CustomerType",
        ]
    ].to_string(index=False)
)


# 5. Investigate zero-guest records
print("\n=== ZERO GUESTS ===")

guest_columns = ["Adults", "Children", "Babies"]

complete_guests = df[guest_columns].notna().all(axis=1)
total_guests = df[guest_columns].sum(axis=1, min_count=3)

zero_guests = df[
    complete_guests & (total_guests == 0)
]

print("Zero-guest records:", len(zero_guests))

print("\nReservation status:")
print(zero_guests["ReservationStatus"].value_counts())

print("\nSample records:")
print(
    zero_guests[
        guest_columns + ["ADR", "IsCanceled"]
    ].head(10).to_string(index=False)
)

print("\nInvestigation completed.")
