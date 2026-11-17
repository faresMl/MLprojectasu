"""Audit LeadTime and MarketSegment drift from training to validation.

Run from project root: python clustering_split_drift.py
Creates two CSVs and a figure. Does not refit preprocessing or train K-Means.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common_preprocessing import prepare_common_data
from clustering_preprocessing import DATA, get_splits


OUT = Path("outputs/clustering_drift")
PARTS = ("train", "validation")  # Leave test untouched for final evaluation.

# Interpret lead time in days, without hiding long-lead reservations.
LEAD_BINS = [-1, 0, 7, 30, 90, 180, 365, np.inf]
LEAD_LABELS = [
    "0", "1-7", "8-30", "31-90", "91-180", "181-365", ">365"
]


def main():
    df, _ = prepare_common_data(DATA)
    splits = get_splits(df)  # Uses the saved FINAL chronological split.
    OUT.mkdir(parents=True, exist_ok=True)

    # BLOCK 1: LeadTime summaries and percentage in each days bin.
    lead_rows = []
    for part in PARTS:
        lead = pd.to_numeric(splits[part]["LeadTime"], errors="raise")
        if lead.isna().any() or not np.isfinite(lead).all() or (lead < 0).any():
            raise ValueError(f"Invalid LeadTime values in {part}")

        distribution = (
            pd.cut(lead, bins=LEAD_BINS, labels=LEAD_LABELS)
            .value_counts(sort=False)
            .reindex(LEAD_LABELS, fill_value=0)
        )
        row = {
            "split": part,
            "bookings": int(len(lead)),
            "mean_days": round(float(lead.mean()), 2),
            "median_days": round(float(lead.median()), 2),
            "p90_days": round(float(lead.quantile(0.90)), 2),
        }
        for label in LEAD_LABELS:
            row[f"{label}_days_pct"] = round(
                100 * int(distribution[label]) / len(lead), 2
            )
        lead_rows.append(row)

    lead_result = pd.DataFrame(lead_rows).set_index("split").loc[list(PARTS)]
    lead_result.to_csv(OUT / "leadtime_drift.csv")

    # BLOCK 2: MarketSegment counts, percentages, and changes vs training.
    segments = {
        part: (
            splits[part]["MarketSegment"].astype("string").str.strip()
            .replace("", pd.NA).fillna("MISSING")
        )
        for part in PARTS
    }
    categories = sorted(set().union(*(set(s.dropna()) for s in segments.values())))
    counts = {
        part: segments[part].value_counts().reindex(categories, fill_value=0)
        for part in PARTS
    }
    market_result = pd.DataFrame({"MarketSegment": categories})
    for part in PARTS:
        market_result[f"{part}_count"] = counts[part].to_numpy(dtype=int)
        market_result[f"{part}_pct"] = (
            100 * counts[part].to_numpy(dtype=float) / len(segments[part])
        ).round(2)

    for part in ("validation",):
        market_result[f"{part}_minus_train_pp"] = (
            market_result[f"{part}_pct"] - market_result["train_pct"]
        ).round(2)

    market_result = market_result.sort_values(
        ["train_count", "MarketSegment"], ascending=[False, True]
    ).reset_index(drop=True)
    market_result.to_csv(OUT / "marketsegment_drift.csv", index=False)

    # BLOCK 3: Figure comparing distribution percentages, not raw counts.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    offsets = np.arange(len(PARTS)) - (len(PARTS) - 1) / 2
    bar_width = 0.38

    x = np.arange(len(LEAD_LABELS))
    for offset, part in zip(offsets, PARTS):
        heights = [lead_result.loc[part, f"{label}_days_pct"] for label in LEAD_LABELS]
        axes[0].bar(x + offset * bar_width, heights, bar_width, label=part)
    axes[0].set_xticks(x, LEAD_LABELS, rotation=30, ha="right")
    axes[0].set_ylabel("Bookings in split (%)")
    axes[0].set_xlabel("LeadTime (days)")
    axes[0].set_title("Lead time by chronological split")
    axes[0].legend()

    x = np.arange(len(market_result))
    for offset, part in zip(offsets, PARTS):
        axes[1].bar(
            x + offset * bar_width,
            market_result[f"{part}_pct"].to_numpy(),
            bar_width,
            label=part,
        )
    axes[1].set_xticks(
        x, market_result["MarketSegment"].tolist(), rotation=45, ha="right"
    )
    axes[1].set_ylabel("Bookings in split (%)")
    axes[1].set_title("Market segment by chronological split")
    axes[1].legend()

    fig.suptitle("H2 booking-pattern drift (descriptive, not model evaluation)")
    fig.tight_layout()
    fig.savefig(OUT / "split_drift.png", dpi=160)
    plt.close(fig)

    # BLOCK 4: Show where to inspect the results.
    print("\nLeadTime by partition:")
    print(lead_result[["bookings", "mean_days", "median_days", "p90_days"]].to_string())
    print("\nLargest MarketSegment change vs training (percentage points):")
    for part in ("validation",):
        change_col = f"{part}_minus_train_pp"
        largest = market_result.loc[market_result[change_col].abs().idxmax()]
        print(
            f"  {part}: {largest['MarketSegment']} "
            f"({largest[change_col]:+.2f} pp)"
        )
    print(f"\nSaved: {OUT / 'leadtime_drift.csv'}")
    print(f"Saved: {OUT / 'marketsegment_drift.csv'}")
    print(f"Saved: {OUT / 'split_drift.png'}")
    print("Test partition not analyzed. No model fitting or K-Means trained.")
    print("Original data and preprocessing files unchanged.")


if __name__ == "__main__":
    main()
