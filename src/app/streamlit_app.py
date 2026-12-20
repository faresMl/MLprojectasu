"""
Home page for the CSE382 H2 City Hotel ML web application.

WHAT THIS FILE DOES:
- Sets up the home page banner, top KPI summary cards, and navigation cards to the 5 task pages.
- Displays 5 interactive tabs: Dataset Overview, Data Quality, EDA, Leakage Policy, and Saved Artifacts.
- IMPORTANT FOR DEFENSE: This app NEVER retrains models on startup — it only loads
  the pre-saved .joblib pipelines from artifacts/ and saved metrics from outputs/.

Run from the project root:
    streamlit run app/streamlit_app.py
"""

# Built-in tools to add the app/ folder to Python's import path so we can import gui_utils
import sys
from pathlib import Path

# Add the folder containing this file (app/) to sys.path so "import gui_utils" always works
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Plotting, table handling, and the Streamlit web UI library
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Shared helper functions for this GUI (data loading, styling, reading JSON/CSV, showing images)
import gui_utils as g

# Configure the browser tab title, wide layout, CSS styling, and left sidebar
g.page_setup("Home")

# Draw the top blue header banner explaining the project
g.hero("🏨 City Hotel (H2) Booking Demand — End-to-End ML System",
       "Regression of ADR · Classification of IsCanceled · Clustering of bookings · PCA/LDA · Model comparison. "
       "All predictions load the saved pipelines in artifacts/ — nothing is retrained when the app starts.")

# Load pre-saved result files from disk so we can show the headline metrics at the top
cfg = g.read_json(g.ADR_FINAL / "Final_Comparison" / "ADR_Selected_Model_Config.json") or {}
cls_test = None
for m in ["random_forest", "decision_tree", "logistic"]:
    cls_test = cls_test or g.read_json(g.OUT / "classification" / "tuned" / f"{m}_test_metrics.json")
km = g.read_csv(g.OUT / "clustering" / "kmeans_tuned_results.csv")

# Create 4 side-by-side metric cards (Dataset size, Regression RMSE, Classification F1, Clustering K)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Bookings", "79,330", help="H2 City Hotel, 31 source variables")
if cfg:
    c2.metric("ADR RMSE (val)", f"{cfg['Validation_RMSE']:.2f}",
              help=f"Deployed XGBoost (tuned): validation R² {cfg['Validation_R2']:.3f}")
if cls_test:
    c3.metric("Cancel F1 (test)", f"{cls_test['f1']:.3f}",
              help=f"Deployed classifier on the held-out test set: ROC-AUC {cls_test['roc_auc']:.3f}")
if km is not None:
    c4.metric("Segments", int(km["Clusters"].iloc[0]),
              help=f"K-Means (tuned): validation silhouette {km['Validation_Silhouette'].iloc[0]:.3f}")

# Add a blank space, then build a 2x3 grid of clickable cards linking to the 5 pages in app/pages/
st.write("")
cols = st.columns(3) + st.columns(3)
pages = [
    ("pages/1_Regression.py", "💲 ADR Regression", "Predict the nightly rate of a booking; compare 3 models × baseline/tuned."),
    ("pages/2_Classification.py", "❌ Cancellation", "Probability a booking gets canceled, with risk level and threshold."),
    ("pages/3_Clustering.py", "🧩 Clustering", "Find the segment of a booking; K-Means, GMM and DBSCAN results."),
    ("pages/4_Dimensionality_Reduction.py", "📉 PCA / LDA", "Explained variance and models with vs without PCA/LDA."),
    ("pages/5_Model_Comparison.py", "🏆 Comparison", "All model families side by side and the deployed models."),
]
for col, (path, title, text) in zip(cols, pages):
    with col:
        g.card(title, text)
        st.page_link(path, label="Open →")

st.divider()

# Load the H2 dataset using our shared prepare_common_data() function (cached so it only loads once)
df, flags = g.load_data()

# Create 5 interactive tabs on the Home page to inspect the dataset and project setup
tab_overview, tab_quality, tab_eda, tab_leak, tab_art = st.tabs(
    ["📋 Dataset overview", "🧪 Data quality", "📊 Exploratory analysis", "🛡️ Leakage policy", "📦 Artifacts"]
)

# ------------------------------------------------------------------
# TAB 1: DATASET OVERVIEW (basic counts, sample rows, column types, stats)
# ------------------------------------------------------------------
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bookings", f"{len(df):,}")
    c2.metric("Source variables", df.shape[1])
    c3.metric("Cancellation rate", f"{df['IsCanceled'].mean():.1%}")
    c4.metric("Mean ADR", f"{df['ADR'].mean():.2f}")

    # Show the first 20 rows of the dataset
    st.markdown("**Sample rows**")
    st.dataframe(df.head(20), width="stretch")

    # Build a summary table showing data type, missing count/%, and unique values for each column
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(2),
        "unique values": df.nunique(),
    })
    st.markdown("**Variables**")
    st.dataframe(info, width="stretch")

    # Show mean, std, min, median, max for all numeric columns
    st.markdown("**Numeric summary statistics**")
    st.dataframe(df.describe().T, width="stretch")

# ------------------------------------------------------------------
# TAB 2: DATA QUALITY (shows the 5 sticky-note flags from common_preprocessing.py)
# ------------------------------------------------------------------
with tab_quality:
    c1, c2, c3 = st.columns(3)
    c1.metric("Exact duplicate rows", f"{int(df.duplicated().sum()):,}")
    c2.metric("Rows in duplicate groups", f"{int(flags['in_duplicate_group'].sum()):,}")
    c3.metric("Agent missing (NULL)", f"{int(df['Agent'].isna().sum()):,}")

    # Display total count of rows flagged for each data-quality issue
    st.markdown("**Data-quality flags** (from `src/common/common_preprocessing.py`)")
    st.dataframe(flags.sum().rename("rows flagged").to_frame(), width="stretch")
    st.caption(
        "Duplicates are kept but grouped so identical records never cross train/validation/test "
        "splits. The extreme ADR=5400 booking (row 8455) is excluded from regression training only."
    )

# ------------------------------------------------------------------
# TAB 3: EXPLORATORY ANALYSIS (interactive plots + pre-saved EDA charts)
# ------------------------------------------------------------------
with tab_eda:
    # Dropdown menu to let the user pick any column to plot live
    col = st.selectbox(
        "Variable to explore",
        ["ADR", "LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "Adults",
         "MarketSegment", "DistributionChannel", "CustomerType", "DepositType",
         "ArrivalDateMonth", "Meal", "ReservedRoomType", "Country"],
    )
    c1, c2 = st.columns(2)

    # Left chart: distribution of the chosen column (histogram for numbers, bar chart for categories)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        if pd.api.types.is_numeric_dtype(df[col]):
            data = df[col].dropna()
            # Clip at 99.5th percentile so extreme outliers don't squash the histogram
            ax.hist(data.clip(upper=data.quantile(0.995)), bins=60, color="#4C72B0")
            ax.set(title=f"{col} distribution (clipped at 99.5th pct.)", xlabel=col, ylabel="Bookings")
        else:
            # Show top 15 most frequent categories
            df[col].value_counts().head(15).plot.bar(ax=ax, color="#4C72B0")
            ax.set(title=f"{col} - top categories", ylabel="Bookings")
        fig.tight_layout()
        st.pyplot(fig)

    # Right chart: cancellation rate broken down by the chosen column
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        if pd.api.types.is_numeric_dtype(df[col]):
            # Split numeric values into 8 quantile buckets and plot cancel rate per bucket
            bins = pd.qcut(df[col], 8, duplicates="drop")
            df.groupby(bins, observed=True)["IsCanceled"].mean().plot.bar(ax=ax, color="#C44E52")
        else:
            # Plot cancel rate for the top 15 categories sorted from lowest to highest
            top = df[col].value_counts().head(15).index
            df[df[col].isin(top)].groupby(col)["IsCanceled"].mean().sort_values().plot.bar(ax=ax, color="#C44E52")
        ax.set(title=f"Cancellation rate by {col}", ylabel="Cancellation rate")
        fig.tight_layout()
        st.pyplot(fig)

    # Display pre-generated EDA figures and summary tables saved in outputs/eda/
    st.markdown("**Saved EDA figures** (`python -m src.common.eda` → `outputs/eda/`)")
    eda_dir = g.OUT / "eda"
    g.show_images(sorted(eda_dir.glob("*.png")))
    with st.expander("EDA tables"):
        g.show_csv(eda_dir / "column_summary.csv", caption="Per-column summary")
        g.show_csv(eda_dir / "numeric_summary.csv", caption="Numeric summary (with skewness)")

    # Display pre-generated ADR distribution and boxplot images
    st.markdown("**Saved ADR distribution diagnostics**")
    g.show_images([
        g.ADR_DIAG / "ADR_Full_Distribution.png",
        g.ADR_DIAG / "ADR_Zoomed_Distribution.png",
        g.ADR_DIAG / "ADR_Full_Boxplot.png",
        g.ADR_DIAG / "ADR_Central_Boxplot.png",
    ])

# ------------------------------------------------------------------
# TAB 4: LEAKAGE POLICY (documents which columns are allowed vs excluded per task)
# ------------------------------------------------------------------
with tab_leak:
    st.markdown("### Prediction points and feature policies")
    st.markdown(
        "- **Regression (ADR)** — prediction at reservation creation, before price finalisation. "
        "19 features; excludes outcome/post-booking fields (IsCanceled, ReservationStatus, "
        "AssignedRoomType, BookingChanges, DaysInWaitingList, DepositType, parking/special requests, "
        "Company).\n"
        "- **Classification (IsCanceled)** — prediction immediately after reservation creation. "
        "21 features; excluded columns and reasons below.\n"
        "- **Clustering** — unsupervised; the outcome (IsCanceled / ReservationStatus) is never "
        "supplied. Selected features in `outputs/clustering/selected_features.csv`."
    )

    # Load and display the classification excluded-columns table from JSON
    policy = g.read_json(g.OUT / "classification" / "feature_policy.json")
    if policy:
        st.markdown("**Classification feature policy** (`outputs/classification/feature_policy.json`)")
        st.dataframe(
            pd.DataFrame(policy["excluded"].items(), columns=["Excluded column", "Reason"]),
            width="stretch", hide_index=True,
        )
        st.write("Selection metric:", policy.get("selection_metric"))

    # Import and list the exact 19 features used by the Regression models
    try:
        from adr_preprocessing import FEATURES as REG_FEATURES

        st.markdown("**Regression features** (`src/regression/adr_preprocessing.py`)")
        st.write(", ".join(REG_FEATURES))
    except Exception as exc:  # pragma: no cover
        st.warning(f"Could not import regression feature policy: {exc}")

# ------------------------------------------------------------------
# TAB 5: ARTIFACTS (lists all saved .joblib model files found in artifacts/)
# ------------------------------------------------------------------
with tab_art:
    st.markdown("Saved preprocessing / model artifacts used for inference:")
    g.artifact_table(sorted(g.ART.rglob("*.joblib")))
    # (Keep your existing st.caption(...) lines right here)