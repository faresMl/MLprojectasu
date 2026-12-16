
import pandas as pd

# Load the original dataset without modifying it
df = pd.read_csv("data/raw/H2.csv")

print("=" * 60)
print("1. DATASET INFORMATION")
print("=" * 60)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nDATA TYPES:")
print(df.dtypes.to_string())


print("\n" + "=" * 60)
print("2. MISSING VALUES")
print("=" * 60)

missing = pd.DataFrame({
    "Missing Count": df.isna().sum(),
    "Missing %": df.isna().mean() * 100
})

print(
    missing[missing["Missing Count"] > 0]
    .sort_values("Missing Count", ascending=False)
    .round(2)
    .to_string()
)


print("\n" + "=" * 60)
print("3. DUPLICATED ROWS")
print("=" * 60)

print("Exact duplicate rows:", df.duplicated().sum())


print("\n" + "=" * 60)
print("4. TARGET VARIABLES")
print("=" * 60)

print("\nADR statistics:")
print(df["ADR"].describe())

print("\nCancellation distribution:")
print(df["IsCanceled"].value_counts(dropna=False))


print("\n" + "=" * 60)
print("5. CATEGORICAL CARDINALITY")
print("=" * 60)

categorical = df.select_dtypes(include=["object", "string"])

print(
    categorical.nunique(dropna=False)
    .sort_values(ascending=False)
    .to_string()
)


print("\n" + "=" * 60)
print("6. BASIC INVALID-VALUE CHECKS")
print("=" * 60)

print("Negative ADR:", (df["ADR"] < 0).sum())
print("Zero ADR:", (df["ADR"] == 0).sum())
print("Negative LeadTime:", (df["LeadTime"] < 0).sum())

guest_count = df["Adults"] + df["Children"] + df["Babies"]

print("Bookings with zero total guests:", (guest_count == 0).sum())
print("Missing total guest counts:", guest_count.isna().sum())

print("\nAudit completed. Original dataset unchanged.")
