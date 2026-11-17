"""One-time setup of frozen CSE382 clustering evaluation cohorts.

Run: python prepare_clustering_cohorts.py
No model is trained and no test or outcome data is accessed.
"""

from clustering_evaluation import (
    DEFAULT_DATA,
    DEFAULT_OUT,
    COMMON_TRAIN_ROWS,
    RANDOM_STATE,
    SILHOUETTE_SAMPLE_ROWS,
    load_train_validation,
    make_cohorts,
    save_cohorts,
    load_and_check_cohorts,
)


def main():
    x_train, x_validation, train_ids, val_ids = load_train_validation(DEFAULT_DATA)

    cohorts = make_cohorts(
        x_train,
        train_ids,
        val_ids,
        common_rows=COMMON_TRAIN_ROWS,
        silhouette_rows=SILHOUETTE_SAMPLE_ROWS,
        seed=RANDOM_STATE,
    )

    # A frozen cohort must not silently change on a later run.
    cohort_file = DEFAULT_OUT / "frozen_cohorts.npz"
    metadata_file = DEFAULT_OUT / "cohort_protocol.json"
    if cohort_file.exists() or metadata_file.exists():
        if not (cohort_file.exists() and metadata_file.exists()):
            raise ValueError("Incomplete frozen cohort outputs; inspect them before proceeding")
        reloaded, summary = load_and_check_cohorts(
            DEFAULT_OUT, x_train, x_validation, train_ids, val_ids,
        )
        print("Existing frozen cohorts verified (not overwritten).")
    else:
        summary = save_cohorts(
            DEFAULT_OUT, cohorts, x_train, x_validation, train_ids, val_ids,
            seed=RANDOM_STATE,
        )
        reloaded, _ = load_and_check_cohorts(
            DEFAULT_OUT, x_train, x_validation, train_ids, val_ids,
        )

    # Prove saved cohorts match deterministic assignments and matrix IDs.
    for name, positions in cohorts.items():
        if not (positions == reloaded[name]).all():
            raise AssertionError(f"Saved cohort did not reload identically: {name}")

    print("\nCSE382 — shared evaluation cohorts frozen")
    print(f"Training bookings:      {summary['n_training']:,}")
    print(f"Validation bookings:    {summary['n_validation']:,}")
    print(f"Common train cohort:    {summary['n_common_train']:,}")
    print(f"Unique train profiles:  {summary['n_unique_train_profiles']:,}")
    print(f"Repeated profile rows: {summary['n_repeated_profile_occurrences']:,}")
    print(f"Silhouette sample:      {summary['n_validation_silhouette_sample']:,} validation rows")
    print("Matrix hashes and saved-row consistency: passed")
    print("No models fitted. Test set and cancellation outcomes: not accessed.")
    print(f"Saved output: {DEFAULT_OUT.resolve()}")


if __name__ == "__main__":
    main()
