
import pandas as pd


def prepare_common_data(csv_path="data/raw/H2.csv"):
    """
    Load and prepare the common H2 dataset.

    This function:
    1. Reads the original CSV.
    2. Normalizes Agent and Company identifiers.
    3. Converts textual NULL markers into missing values.
    4. Creates separate data-quality flags.
    5. Preserves all rows and the original source columns.

    It does not perform model-specific imputation,
    encoding, scaling, or outlier removal.
    """

    # Read the CSV into a pandas DataFrame.
    # This does not change the file stored on disk.
    df = pd.read_csv(csv_path)

    # Keep the initial dataset shape so that we can
    # verify that preparation has not deleted rows
    # or introduced additional source columns.
    original_shape = df.shape

    # ------------------------------------------------
    # STEP 1: NORMALIZE MISSING IDENTIFIERS
    # ------------------------------------------------

    for column in ["Agent", "Company"]:

        # Convert identifiers to pandas' nullable
        # string type.
        #
        # These values represent category/ID labels,
        # not continuous numerical quantities.
        #
        # .str.strip() removes whitespace at both ends.
        # Example: " NULL  " becomes "NULL".
        values = df[column].astype("string").str.strip()

        # Find strings that represent missing data.
        #
        # .str.upper() makes the comparison
        # case-insensitive.
        #
        # .eq("NULL") identifies the NULL marker.
        #
        # .fillna(False) ensures an already-missing
        # value is not treated as a matching string.
        null_mask = (
            values.str.upper()
            .eq("NULL")
            .fillna(False)
        )

        # Count markers before replacing them.
        # This provides evidence that our correction
        # is actually detecting the expected records.
        print(
            f"{column} NULL markers found:",
            int(null_mask.sum())
        )

        # Replace identified placeholders with pd.NA.
        #
        # .mask(condition, value) replaces values
        # wherever condition is True.
        #
        # Genuine agency/company IDs remain unchanged
        # except for surrounding whitespace removal.
        df[column] = values.mask(null_mask, pd.NA)

    # ------------------------------------------------
    # STEP 2: CREATE DATA-QUALITY FLAGS
    # ------------------------------------------------

    # Create a separate DataFrame with the same
    # row indices as the original dataset.
    #
    # Separating these flags avoids changing the
    # original 31-column source schema.
    flags = pd.DataFrame(index=df.index)

    # Compute total guests for each reservation.
    #
    # axis=1: add values horizontally across columns.
    #
    # min_count=3: require all three guest counts.
    # If Children is missing, total_guests stays missing.
    total_guests = df[
        ["Adults", "Children", "Babies"]
    ].sum(axis=1, min_count=3)

    # Flag reservations without any recorded guests.
    # We do not remove these records automatically.
    flags["zero_guests"] = total_guests.eq(0)

    # Flag incomplete guest-count information.
    flags["missing_guest_count"] = total_guests.isna()

    # Flag zero ADR values for investigation.
    flags["zero_adr"] = df["ADR"].eq(0)

    # Identify unusually high ADR values.
    #
    # 500 is an exploratory threshold, not a
    # justified threshold for deleting records.
    flags["adr_above_500"] = df["ADR"].gt(500)

    # Identify all rows belonging to duplicate groups.
    #
    # keep=False marks every occurrence, including
    # the first occurrence of each identical row.
    #
    # IMPORTANT: This runs after identifier
    # normalization, so counts may change if
    # whitespace previously made rows appear unique.
    flags["in_duplicate_group"] = df.duplicated(
        keep=False
    )

    # ------------------------------------------------
    # STEP 3: VERIFY DATA INTEGRITY
    # ------------------------------------------------

    # Check that no records or source variables
    # were added or removed.
    assert df.shape == original_shape, (
        "Data shape changed unexpectedly."
    )

    # Return the prepared data and quality flags
    # as separate objects.
    return df, flags


if __name__ == "__main__":

    # Execute the function using the default CSV path.
    data, quality_flags = prepare_common_data()

    # Show the resulting dataset dimensions.
    print("\nDataset shape:", data.shape)

    # Confirm that missing-value conversion worked.
    print("\nMissing values after NULL conversion:")
    print(
        data[
            ["Agent", "Company", "Country", "Children"]
        ].isna().sum()
    )

    # Show how many rows meet each quality condition.
    print("\nQuality-flag counts:")
    print(quality_flags.sum())

    # Confirm that no file-writing operation occurred.
    print("\nOriginal H2.csv was not modified.")
