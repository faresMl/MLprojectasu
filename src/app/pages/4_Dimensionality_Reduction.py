"""
Dimensionality Reduction page in the Streamlit GUI (PCA & LDA).

WHAT THIS PAGE DOES:
1. Regression (ADR): Shows PCA scree/variance plots and compares the 3 regression models
   with vs without PCA (explaining why the deployed model keeps the original features).
2. Classification: Compares original features vs PCA vs LDA (including the 2D LDA projection).
3. Run: Optional buttons to regenerate the classification PCA/LDA outputs.

DEFENSE RULE: Every PCA/LDA transform is fitted inside the pipeline on training data only;
comparisons use the validation split.
"""

# Add the app/ folder to Python's import path so "import gui_utils" always works
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Streamlit web UI library and shared GUI helpers
import streamlit as st

import gui_utils as g

# Configure the browser tab title, icon, CSS styling, and sidebar status
g.page_setup("PCA / LDA", "📉")

# Draw the top blue header banner explaining leakage-safe dimensionality reduction
g.hero("📉 Dimensionality Reduction — PCA & LDA",
       "Every PCA/LDA transform is fitted inside the model pipeline on training data only; comparisons use the validation split.")

# Shortcuts to saved dimensionality-reduction outputs (classification) and ADR PCA results
DIM = g.OUT / "dimensionality"
PCA_DIR = g.ADR_FINAL / "PCA"

# Create the 3 tabs on this page
tab_reg, tab_cls, tab_run = st.tabs(
    ["💲 Regression (ADR) — with vs without PCA", "❌ Classification — original vs PCA vs LDA", "⚙️ Run"]
)

# ------------------------------------------------------------------
# TAB 1: REGRESSION PCA STUDY (compares original 19 features vs PCA)
# ------------------------------------------------------------------
with tab_reg:
    st.markdown("PCA on the 390 processed ADR features (one-hot + scaled numeric + cyclical month).")
    # Show how many components are needed to hit variance targets (e.g., 90%, 95%, 99%)
    g.show_csv(PCA_DIR / "ADR_PCA_Threshold_Comparison.csv", caption="Components needed per variance target")
    # Display scree and cumulative explained-variance plots
    g.show_images([PCA_DIR / "ADR_PCA_Scree_Plot.png", PCA_DIR / "ADR_PCA_Cumulative_Variance.png"])
    st.markdown("### Three regression models with and without PCA")
    # Compare Decision Tree, Random Forest, and XGBoost with vs without PCA
    g.show_csv(PCA_DIR / "Model_Comparison" / "ADR_PCA_Comparison.csv")
    g.show_images(sorted((PCA_DIR / "Model_Comparison").glob("*.png")))
    st.info("Conclusion (ADR_Selected_Model_Config.json): PCA configurations produced higher validation "
            "RMSE, so the deployed model uses the original features.")

# ------------------------------------------------------------------
# TAB 2: CLASSIFICATION PCA & LDA (original vs PCA vs LDA)
# ------------------------------------------------------------------
with tab_cls:
    summary = g.read_csv(DIM / "classification_pca_summary.csv")
    if summary is not None:
        r = summary.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Processed features", int(r["processed_features"]))
        c2.metric("Variance kept", f"{r['variance_threshold']:.0%}")
        c3.metric("Principal components", int(r["components_retained"]))
    g.show_images([DIM / "classification_pca_variance.png"], cols=1)
    st.markdown("### Two classifiers with and without PCA")
    g.show_csv(DIM / "classification_pca_comparison.csv")
    st.markdown("### Logistic Regression: original vs PCA vs LDA features")
    g.show_csv(DIM / "classification_original_pca_lda.csv")
    g.show_images([DIM / "classification_original_pca_lda_f1.png", DIM / "classification_lda_projection.png"])
    # Binary classification (classes=2) limits LDA to at most (classes - 1) = 1 discriminant axis
    st.caption("LDA on a binary target can produce at most 1 component (classes − 1).")
    with st.expander("Explained variance per component"):
        g.show_csv(DIM / "classification_pca_explained_variance.csv")

# ------------------------------------------------------------------
# TAB 3: RUN (optional buttons to regenerate PCA/LDA outputs)
# ------------------------------------------------------------------
with tab_run:
    st.markdown("Regenerate the classification PCA/LDA results (≈1 minute each).")
    c1, c2 = st.columns(2)
    with c1:
        g.run_module("src.dimensionality.pca", label="Run PCA study")
    with c2:
        g.run_module("src.dimensionality.lda", label="Run original vs PCA vs LDA")
    # Keep your existing final st.caption(...) line from the file right here