"""
Cross-family model comparison and deployed (selected) models page.

WHAT THIS PAGE DOES:
- Pulls together the final validation/test tables and bar charts across all three tasks:
  Regression (ADR), Classification (IsCanceled), and Clustering.
- States the pre-test selection criterion for each deployed model (e.g., lowest validation
  RMSE for Regression, highest validation F1 for Classification).
- Shows side-by-side PCA/LDA comparison tables at the bottom.
"""

# Add the app/ folder to Python's import path so "import gui_utils" always works
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Plotting, table handling, and the Streamlit web UI library
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Shared GUI helpers (artifact/CSV/JSON loaders, styling, page setup)
import gui_utils as g

# Configure the browser tab title, icon, CSS styling, and sidebar status
g.page_setup("Model Comparison", "🏆")

# Draw the top blue header banner
g.hero("🏆 Model Comparison & Selected Models",
       "Every model family, baseline vs tuned, with the stated selection criterion for each deployed model.")

# ------------------------------------------------------------------
# 1. REGRESSION (ADR) — baseline vs tuned validation & held-out test
# ------------------------------------------------------------------
st.header("💲 Regression (ADR)")
reg = g.read_csv(g.ADR_FINAL / "Test_Evaluation" / "ADR_Final_Test_Results.csv")
cfg = g.read_json(g.ADR_FINAL / "Final_Comparison" / "ADR_Selected_Model_Config.json")
if cfg:
    st.success(f"**Deployed:** {cfg['Selected_Model']} ({cfg['Configuration']}, {cfg['Feature_Representation']}) "
               f"— criterion: lowest {cfg['Selection_Metric']} on the validation set, chosen before the test set was opened.")
if reg is not None:
    cols = ["Model", "Configuration", "Validation_MAE", "Validation_RMSE", "Validation_R2",
            "Test_MAE", "Test_RMSE", "Test_R2", "Training_Time_Seconds", "Selected_Before_Test"]
    st.dataframe(reg[cols], width="stretch", hide_index=True)
    # Bar chart comparing baseline vs tuned validation RMSE (lower is better)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    reg.pivot_table(index="Model", columns="Configuration", values="Validation_RMSE").plot.bar(
        ax=ax, color=["#8DA0CB", "#4C72B0"])
    ax.set(title="Validation RMSE (lower is better)", ylabel="RMSE")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    st.pyplot(fig)

# ------------------------------------------------------------------
# 2. CLASSIFICATION (IsCanceled) — baseline vs tuned F1 & test scores
# ------------------------------------------------------------------
st.header("❌ Classification (IsCanceled)")
rows = []
for m in ["logistic", "decision_tree", "random_forest"]:
    for v in ["baseline", "tuned"]:
        df = g.read_csv(g.OUT / "classification" / v / f"{m}_{v}_metrics.csv")
        if df is not None:
            rows.append(df)
if rows:
    cls = pd.concat(rows, ignore_index=True)
    # Selection rule: highest validation F1, tie-broken by ROC-AUC
    best = cls.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
    st.success(f"**Deployed:** {best['model']} ({best['variant']}) — criterion: highest validation F1, "
               "tie-break ROC-AUC (outputs/classification/feature_policy.json).")
    st.dataframe(cls[["model", "variant", "cv_f1_mean", "cv_f1_std", "accuracy", "precision", "recall",
                      "f1", "roc_auc", "average_precision", "train_seconds"]],
                 width="stretch", hide_index=True)
    test = g.read_json(g.OUT / "classification" / "tuned" / f"{best['model']}_test_metrics.json")
    if test:
        st.markdown("**Final held-out test performance of the deployed classifier**")
        st.dataframe(pd.DataFrame([test]), width="stretch", hide_index=True)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    cls.pivot_table(index="model", columns="variant", values="f1").plot.bar(ax=ax, color=["#8DA0CB", "#4C72B0"])
    ax.set(title="Validation F1 (higher is better)", ylabel="F1", ylim=(0.5, 0.85))
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    st.pyplot(fig)

# ------------------------------------------------------------------
# 3. CLUSTERING — internal validation metrics across all 3 algorithms
# ------------------------------------------------------------------
st.header("🧩 Clustering")
cl = g.OUT / "clustering"
parts = []
for name, file in [("K-Means", "kmeans_comparison.csv"), ("GMM", "gmm_comparison.csv"),
                   ("DBSCAN", "dbscan_final_comparison.csv")]:
    df = g.read_csv(cl / file)
    if df is not None:
        df = df.rename(columns={"Validation_Clusters": "Clusters"})
        df.insert(0, "Algorithm", name)
        parts.append(df[["Algorithm", "Version", "Clusters", "Validation_Silhouette", "Validation_DBI"]])
if parts:
    st.dataframe(pd.concat(parts, ignore_index=True), width="stretch", hide_index=True)
    st.caption("Internal criteria only — Silhouette (higher better), Davies–Bouldin (lower better). "
               "DBSCAN scores exclude noise points, so they are not directly comparable.")

# ------------------------------------------------------------------
# 4. DIMENSIONALITY REDUCTION — side-by-side summary tables
# ------------------------------------------------------------------
st.header("📉 Dimensionality reduction")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Regression: with vs without PCA**")
    g.show_csv(g.ADR_FINAL / "PCA" / "Model_Comparison" / "ADR_PCA_Comparison.csv")
with c2:
    st.markdown("**Classification: original vs PCA vs LDA**")
    # Keep your existing g.show_csv(g.OUT / "dimensionality" / "classification_original_pca_lda.csv") line here