"""Exploratory data analysis of H2.csv - saved tables and figures.

The other scripts in src/common (audit_h2, investigate_h2,
investigate_relationships, final_validation) print their findings to the
console.  This module saves the same kind of evidence as files so it can be
used in the report and shown in the GUI:

    outputs/eda/dataset_overview.json       shape, duplicates, target balance
    outputs/eda/column_summary.csv          type, missing, unique values, range per column
    outputs/eda/numeric_summary.csv         describe() + skewness of numeric columns
    outputs/eda/missing_values.png
    outputs/eda/adr_distribution.png        target of Task A (skewed, outliers)
    outputs/eda/numeric_distributions.png   skewed count variables
    outputs/eda/cancellation_rates.png      target of Task B by key variables
    outputs/eda/correlation_heatmap.png     Spearman correlation of numeric columns

Uses the team's shared loader (NULL in Agent/Company -> missing). The raw
file is never modified.

Run:  python -m src.common.eda
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.common_preprocessing import prepare_common_data  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "H2.csv"
OUT = ROOT / "outputs" / "eda"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
BLUE, RED = "#3a6fd8", "#d0453b"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, flags = prepare_common_data(DATA)
    numeric = df.select_dtypes("number").columns.tolist()

    # ---- overview -------------------------------------------------------
    overview = {
        "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "cancellation_rate_pct": round(100 * df["IsCanceled"].mean(), 2),
        "adr_mean": round(float(df["ADR"].mean()), 2), "adr_median": float(df["ADR"].median()),
        "adr_max": float(df["ADR"].max()), "adr_zero_rows": int((df["ADR"] == 0).sum()),
        "arrival_range": f"{df['ArrivalDateYear'].min()}-{df['ArrivalDateYear'].max()}",
        "data_quality_flags": {k: int(v.sum()) for k, v in flags.items()},
    }
    (OUT / "dataset_overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")

    # ---- per-column summary ---------------------------------------------
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "Column": col, "Dtype": str(s.dtype), "Missing": int(s.isna().sum()),
            "Missing_pct": round(100 * s.isna().mean(), 2), "Unique": int(s.nunique()),
            "Min": s.min() if col in numeric else "", "Max": s.max() if col in numeric else "",
            "Most_frequent": s.mode().iloc[0] if s.notna().any() else "",
        })
    pd.DataFrame(rows).to_csv(OUT / "column_summary.csv", index=False)
    desc = df[numeric].describe().T
    desc["skewness"] = df[numeric].skew()
    desc.round(3).to_csv(OUT / "numeric_summary.csv")

    # ---- missing values -------------------------------------------------
    miss = df.isna().mean().mul(100).sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7, 3))
    miss.plot.barh(ax=ax, color=BLUE)
    ax.set(xlabel="% missing", title="Missing values (after NULL -> missing)")
    for i, v in enumerate(miss):
        ax.text(v, i, f" {v:.2f}%", va="center")
    save(fig, "missing_values.png")

    # ---- ADR (regression target) ----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    df["ADR"].plot.hist(bins=100, ax=axes[0], color=BLUE)
    axes[0].set(title="ADR - full range", xlabel="ADR")
    df.loc[df["ADR"] < 400, "ADR"].plot.hist(bins=80, ax=axes[1], color=BLUE)
    axes[1].set(title="ADR < 400 (zoomed)", xlabel="ADR")
    order = [m for m in MONTHS if m in set(df["ArrivalDateMonth"])]
    df.groupby("ArrivalDateMonth")["ADR"].median().reindex(order).plot(ax=axes[2], marker="o", color=BLUE)
    axes[2].set(title="Median ADR by arrival month", xlabel="")
    axes[2].tick_params(axis="x", rotation=60)
    save(fig, "adr_distribution.png")

    # ---- skewed numeric variables ---------------------------------------
    cols = ["LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "PreviousCancellations",
            "BookingChanges", "DaysInWaitingList"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for ax, col in zip(axes.ravel(), cols):
        df[col].plot.hist(bins=60, ax=ax, color=BLUE, log=True)
        ax.set(title=f"{col} (skew {df[col].skew():.1f})", ylabel="count (log)")
    save(fig, "numeric_distributions.png")

    # ---- cancellations (classification target) --------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    (df.groupby("MarketSegment")["IsCanceled"].mean() * 100).sort_values().plot.barh(ax=axes[0], color=RED)
    axes[0].set(title="Cancellation rate by market segment", xlabel="%")
    (df.groupby("DepositType")["IsCanceled"].mean() * 100).sort_values().plot.barh(ax=axes[1], color=RED)
    axes[1].set(title="Cancellation rate by deposit type", xlabel="%")
    bins = pd.cut(df["LeadTime"], [-1, 7, 30, 90, 180, 365, 1000])
    (df.groupby(bins, observed=True)["IsCanceled"].mean() * 100).plot.bar(ax=axes[2], color=RED, rot=30)
    axes[2].set(title="Cancellation rate by lead time (days)", ylabel="%", xlabel="")
    save(fig, "cancellation_rates.png")

    # ---- correlations ---------------------------------------------------
    corr = df[numeric].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(numeric)), numeric, rotation=90, fontsize=8)
    ax.set_yticks(range(len(numeric)), numeric, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Spearman correlation of numeric variables")
    save(fig, "correlation_heatmap.png")

    print(json.dumps(overview, indent=2))
    print(f"Saved EDA tables and figures in {OUT}")


if __name__ == "__main__":
    main()
