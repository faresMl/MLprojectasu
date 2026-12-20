# Bring in pandas (the tool for working with tables) and call it "pd"
import pandas as pd


# Create a reusable function that opens the hotel data file by default
def prepare_common_data(csv_path="data/raw/H2.csv"):
    """
    Opens the H2 hotel dataset and does basic shared cleanup:
    1. Loads the CSV file.
    2. Cleans extra spaces in Agent and Company IDs.
    3. Turns the text "NULL" into a real missing value.
    4. Makes a separate checklist of weird/duplicate rows.
    5. Keeps all original rows and columns untouched.

    WHY NOT fill missing numbers, scale values, or delete bad rows here?
    - Prevents DATA LEAKAGE: this runs BEFORE splitting into train (study notes)
      and test (final exam). Calculating averages/medians or scaling on the whole
      table would let test-set info sneak into training.
    - Different tasks, different rules: Regression, Classification, and Clustering
      each handle missing values and outliers in their own way.
    """

    # Open the CSV file as a table called "df" (never changes the original file on disk)
    df = pd.read_csv(csv_path)

    # Save the starting size (rows, columns) so we can check nothing was lost at the end
    original_shape = df.shape

    # ------------------------------------------------
    # STEP 1: FIX THE "NULL" TEXT IN AGENT AND COMPANY
    # ------------------------------------------------
    # Safe to do before train/test split because it checks one cell at a time
    # (no row peeks at any other row, so zero data leakage).

    # Repeat the same cleanup for both "Agent" and "Company" columns
    for column in ["Agent", "Company"]:

        # .astype("string"): Treats every entry as text instead of a number
        # (because Agent 9 and Company 40 are just ID labels, not numbers you do math on)
        # .str.strip(): Removes extra spaces at both ends (e.g., " NULL " -> "NULL")
        values = df[column].astype("string").str.strip()

        # Make a True/False checklist for rows that say "NULL"
        # .str.upper(): Ignores small/capital letters ("null" == "NULL")
        # .eq("NULL"): Marks True if the cell says "NULL", and False otherwise
        # .fillna(False): Keeps already-empty cells as False
        null_mask = (
            values.str.upper()
            .eq("NULL")
            .fillna(False)
        )

        # Count how many True values (1 each) were found and print the total as proof
        print(
            f"{column} NULL markers found:",
            int(null_mask.sum())
        )

        # .mask(): Wherever the checklist is True, replace "NULL" with a real blank (pd.NA)
        # Real Agent/Company IDs stay untouched (just without extra spaces)
        df[column] = values.mask(null_mask, pd.NA)

    # ------------------------------------------------
    # STEP 2: MARK WEIRD / DUPLICATE ROWS (DO NOT DELETE)
    # ------------------------------------------------

    # Make a separate True/False checklist table ("flags") with the exact same row numbers as df
    # Keeping it separate means we don't mess up the original 31 columns of df
    flags = pd.DataFrame(index=df.index)

    # Add Adults + Children + Babies for each booking
    # axis=1: add across the row (left to right)
    # min_count=3: all 3 numbers must exist; if Children is blank, keep the total blank (don't fake it as 0)
    total_guests = df[
        ["Adults", "Children", "Babies"]
    ].sum(axis=1, min_count=3)

    # Flag 1: Bookings with 0 guests total (we only mark them, never auto-delete)
    flags["zero_guests"] = total_guests.eq(0)

    # Flag 2: Bookings where a guest count is missing (like missing Children)
    flags["missing_guest_count"] = total_guests.isna()

    # Flag 3: Bookings where the room price (ADR) is 0 (free/complimentary stays or errors)
    flags["zero_adr"] = df["ADR"].eq(0)

    # Flag 4: Bookings with a crazy high room price (ADR > 500)
    # .gt(500) means "greater than 500" — just a warning sign to inspect, not a rule to delete
    flags["adr_above_500"] = df["ADR"].gt(500)

    # Flag 5: Bookings that are exact copies of another row
    # keep=False marks EVERY copy (both the first one and the repeats) as True
    # Runs AFTER Step 1 so extra spaces don't hide matching rows
    flags["in_duplicate_group"] = df.duplicated(
        keep=False
    )

    # ------------------------------------------------
    # STEP 3: SAFETY CHECK & RETURN BOTH TABLES
    # ------------------------------------------------

    # Safety check: stop with an error if any row or column was accidentally added or deleted
    assert df.shape == original_shape, (
        "Data shape changed unexpectedly."
    )

    # Hand back two separate tables: the cleaned data (df) and the warning checklist (flags)
    return df, flags


# Only runs if you run THIS file directly as a quick test
# (skipped automatically when Regression, Classification, or Clustering import this function)
if __name__ == "__main__":

    # Run the function on the default H2.csv file
    data, quality_flags = prepare_common_data()

    # Print final rows and columns (should stay 79,330 x 31)
    print("\nDataset shape:", data.shape)

    # Count and print empty cells in these 4 columns to prove "NULL" was converted
    print("\nMissing values after NULL conversion:")
    print(
        data[
            ["Agent", "Company", "Country", "Children"]
        ].isna().sum()
    )

    # Count and print how many rows triggered each of the 5 warning flags
    print("\nQuality-flag counts:")
    print(quality_flags.sum())

    # Confirm the original H2.csv file on disk was never overwritten
    print("\nOriginal H2.csv was not modified.")