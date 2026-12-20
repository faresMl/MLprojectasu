"""
Task C — Booking Segmentation page in the Streamlit GUI.

WHAT THIS PAGE DOES:
1. Assign a booking: Lets the user enter booking details and assigns the booking to a
   cluster segment (or noise point -1 for DBSCAN) using saved K-Means, GMM, or DBSCAN artifacts.
2. Results & comparison: Shows unified evaluation tables, baseline-vs-tuned summaries, and PCA plots.
3. Cluster interpretation: Displays cluster distributions, numerical/categorical profiles, and features.
4. Parameter optimisation: Shows unsupervised tuning searches (Silhouette, Davies-Bouldin, BIC, eps).
5. Run clustering: Optional buttons to evaluate or run clustering scripts in src/clustering/.

DEFENSE RULE: IsCanceled and ReservationStatus are never used as inputs or to pick hyperparameters.
"""

# Add the app/ folder to Python's import path so "import gui_utils" always works
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Math/arrays, tables, and the Streamlit web UI library
import numpy as np
import pandas as pd
import streamlit as st

# Shared GUI helpers (data loading, artifact loading, styling, runner buttons)
import gui_utils as g

# Configure the browser tab title, icon, CSS styling, and sidebar status
g.page_setup("Clustering", "🧩")

# Draw the top blue header banner explaining Task C
g.hero("🧩 Task C — Booking Segmentation",
       "Unsupervised clustering with K-Means, GMM and DBSCAN. IsCanceled / ReservationStatus are never used as inputs or to choose hyperparameters.")

# Shortcuts to clustering outputs and algorithm display names
CL_OUT = g.OUT / "clustering"
ALGOS = {"kmeans": "K-Means", "gmm": "Gaussian Mixture (GMM)", "dbscan": "DBSCAN"}


def comparison_table():
    """Combine baseline and tuned validation metrics across K-Means, GMM, and DBSCAN into one table."""
    rows = []
    km = g.read_csv(CL_OUT / "kmeans_comparison.csv")
    if km is not None:
        for r in km.itertuples():
            rows.append({"Algorithm": "K-Means", "Version": r.Version,
                         "Parameters": f"k={r.Clusters}, init={r.Initialization}, n_init={r.N_Init}",
                         "Clusters": r.Clusters, "Validation_Silhouette": r.Validation_Silhouette,
                         "Validation_DBI": r.Validation_DBI})
    gm = g.read_csv(CL_OUT / "gmm_comparison.csv")
    if gm is not None:
        for r in gm.itertuples():
            rows.append({"Algorithm": "GMM", "Version": r.Version,
                         "Parameters": f"k={r.Clusters}, cov={r.Covariance_Type}, n_init={r.N_Init}, reg={r.Reg_Covar}",
                         "Clusters": r.Clusters, "Validation_Silhouette": r.Validation_Silhouette,
                         "Validation_DBI": r.Validation_DBI})
    db = g.read_csv(CL_OUT / "dbscan_final_comparison.csv")
    if db is not None:
        for r in db.itertuples():
            rows.append({"Algorithm": "DBSCAN", "Version": r.Version,
                         "Parameters": f"eps={r.Epsilon:.3f}, min_samples={r.Min_Samples}, noise={r.Validation_Noise_pct:.1f}%",
                         "Clusters": r.Validation_Clusters, "Validation_Silhouette": r.Validation_Silhouette,
                         "Validation_DBI": r.Validation_DBI})
    return pd.DataFrame(rows)


# Create the 5 interactive tabs for exploring and testing clustering
tab_assign, tab_res, tab_profiles, tab_tune, tab_run = st.tabs(
    ["🔮 Assign a booking", "📈 Results & comparison", "🔍 Cluster interpretation",
     "🎛️ Parameter optimisation", "⚙️ Run clustering"]
)

# ------------------------------------------------------------------
# TAB 1: ASSIGN A BOOKING (live inference using saved scaler + encoder + model)
# ------------------------------------------------------------------
with tab_assign:
    # Discover saved clustering .joblib artifacts in artifacts/
    available = [p.stem for p in sorted(g.ART.glob("*.joblib"))
                 if p.stem.split("_")[0] in ALGOS]
    if not available:
        st.error("No clustering artifacts found. Use the *Run clustering* tab.")
    else:
        default = available.index("kmeans_tuned") if "kmeans_tuned" in available else 0
        choice = st.selectbox("Saved clustering model", available, index=default)
        art = g.load_artifact(g.ART / f"{choice}.joblib")

        # Show which features and ADR cap were saved during training
        st.caption(f"Numerical: {', '.join(art['num'])} · Categorical: {', '.join(art['cat'])} "
                   f"· ADR capped at {art['adr_cap']:.2f} (training 99.9th percentile)")

        # Booking input form for unsupervised segment assignment
        with st.form("cl_form"):
            c1, c2, c3, c4 = st.columns(4)
            b = {
                "LeadTime": c1.number_input("Lead time (days)", 0, 800, 60),
                "ADR": c2.number_input("ADR", 0.0, 1000.0, 100.0),
                "PreviousCancellations": c3.number_input("Previous cancellations", 0, 30, 0),
                "TotalOfSpecialRequests": c4.number_input("Special requests", 0, 5, 0),
            }
            c1, c2, c3, c4, c5 = st.columns(5)
            adults = c1.number_input("Adults", 0, 10, 2)
            children = c2.number_input("Children", 0, 10, 0)
            babies = c3.number_input("Babies", 0, 10, 0)
            wkend = c4.number_input("Weekend nights", 0, 20, 1)
            wk = c5.number_input("Week nights", 0, 50, 2)
            b["TotalGuests"] = adults + children + babies
            b["TotalNights"] = wkend + wk

            cols = st.columns(3)
            for i, c in enumerate(art["cat"]):
                with cols[i % 3]:
                    if c == "ArrivalDateMonth":
                        b[c] = st.selectbox("Arrival month", g.MONTHS, index=6)
                    else:
                        b[c] = g.select_cat(c, c, "cl_" + c)
            submitted = st.form_submit_button("Assign cluster", type="primary")

        if submitted:
            # 1. Apply the same ADR cap used during training, then scale numeric + encode categorical features
            row = pd.DataFrame([b])
            row["ADR"] = row["ADR"].clip(upper=art["adr_cap"])
            X = np.hstack([art["scaler"].transform(row[art["num"]]),
                           art["encoder"].transform(row[art["cat"]])])

            # 2. Predict segment (DBSCAN uses nearest-core-point helper; K-Means/GMM use .predict)
            algo = choice.split("_")[0]
            if algo == "dbscan":
                from src.clustering.baseline.model_c import predict_dbscan

                label = int(predict_dbscan(art["model"], X)[0])
            else:
                label = int(art["model"].predict(X)[0])

            # 3. Display result (-1 means unusual/noise point for DBSCAN)
            if label == -1:
                st.warning("### Noise point (-1): no training core point within eps — an unusual booking.")
            else:
                st.success(f"### Assigned to cluster **{label}**")

            # For GMM, also show soft cluster membership probabilities
            if algo == "gmm":
                probs = art["model"].predict_proba(X)[0]
                st.bar_chart(pd.Series(probs, index=[f"Cluster {i}" for i in range(len(probs))],
                                       name="membership probability"))

            # Highlight the assigned cluster row inside the saved training means profile table
            version = choice.split("_", 1)[1]
            means = g.read_csv(CL_OUT / f"{algo}_{version}_means.csv")
            if means is None:
                means = g.read_csv(CL_OUT / f"{algo}_{version}_numerical_profile.csv")
            if means is not None:
                key = means.columns[0]
                st.markdown("**Training profile of each cluster (means)** — assigned cluster highlighted")
                st.dataframe(
                    means.style.apply(
                        lambda r: ["background-color: #fff3b0" if r[key] == label else "" for _ in r], axis=1),
                    width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 2: RESULTS & COMPARISON (unified metrics, PCA plots, tables)
# ------------------------------------------------------------------
with tab_res:
    st.markdown("### 📊 Unified evaluation — same protocol for all 6 models (`src/clustering/evaluation.py`)")
    ev = g.show_csv(CL_OUT / "clustering_evaluation_summary.csv")
    if ev is None:
        g.run_module("src.clustering.evaluation", label="Run the clustering evaluation")
    g.show_csv(CL_OUT / "clustering_baseline_vs_tuned.csv", caption="Baseline → tuned (validation)")
    g.show_images([CL_OUT / "clustering_evaluation_metrics.png", CL_OUT / "clustering_tuned_test_pca.png"], cols=1)
    st.markdown("**Cluster interpretation (tuned models, validation split)** — cancellation rate is "
                "computed after clustering for interpretation only; it is never an input.")
    g.show_csv(CL_OUT / "clustering_cluster_interpretation.csv")
    table = comparison_table()
    if not table.empty:
        st.markdown("### Baseline vs optimised — all algorithms (validation split)")
        st.dataframe(table, width="stretch", hide_index=True)
        st.caption("Higher Silhouette and lower Davies–Bouldin are better. DBSCAN scores exclude noise points.")
        st.bar_chart(table.assign(Model=table["Algorithm"] + " " + table["Version"])
                     .set_index("Model")["Validation_Silhouette"])
    st.markdown("### PCA 2-D visualisations of the clusters")
    g.show_images([CL_OUT / f"{a}_{v}_pca.png" for a in ("kmeans", "gmm") for v in ("baseline", "tuned")]
                  + [CL_OUT / "dbscan_baseline_pca.png", CL_OUT / "dbscan_baseline_test_pca.png",
                     CL_OUT / "dbscan_tuned_test_pca.png"])
    with st.expander("Detailed result files"):
        for f in ["kmeans_baseline_results.csv", "kmeans_tuned_results.csv", "gmm_baseline_results.csv",
                  "gmm_tuned_results.csv", "dbscan_final_comparison.csv"]:
            g.show_csv(CL_OUT / f, caption=f)

# ------------------------------------------------------------------
# TAB 3: CLUSTER INTERPRETATION (sizes, means/medians, categorical breakdowns)
# ------------------------------------------------------------------
with tab_profiles:
    algo = st.selectbox("Algorithm", list(ALGOS), format_func=ALGOS.get, key="prof_algo")
    version = st.radio("Version", ["tuned", "baseline"], horizontal=True, key="prof_ver")
    st.markdown("**Cluster sizes**")
    g.show_csv(CL_OUT / f"{algo}_{version}_distribution.csv")
    st.markdown("**Numerical profile**")
    if (CL_OUT / f"{algo}_{version}_means.csv").exists():
        g.show_csv(CL_OUT / f"{algo}_{version}_means.csv", caption="Means")
        g.show_csv(CL_OUT / f"{algo}_{version}_medians.csv", caption="Medians")
    else:
        g.show_csv(CL_OUT / f"{algo}_{version}_numerical_profile.csv")
    st.markdown("**Categorical profile**")
    cat_file = CL_OUT / f"{algo}_{version}_categorical.csv"
    g.show_csv(cat_file if cat_file.exists() else CL_OUT / f"{algo}_{version}_categorical_profile.csv")
    with st.expander("Feature selection for clustering"):
        g.show_csv(CL_OUT / "selected_features.csv", caption="Selected features")
        g.show_csv(CL_OUT / "feature_analysis.csv", caption="Feature analysis")

# ------------------------------------------------------------------
# TAB 4: PARAMETER OPTIMISATION (unsupervised grid searches & diagnostics)
# ------------------------------------------------------------------
with tab_tune:
    st.markdown("Systematic searches using unsupervised criteria only (Silhouette, Davies–Bouldin, "
                "inertia/BIC, minimum cluster size, stability).")
    algo = st.selectbox("Algorithm", list(ALGOS), format_func=ALGOS.get, key="tune_algo")
    if algo == "kmeans":
        g.show_images([CL_OUT / "kmeans_elbow.png", CL_OUT / "kmeans_metrics_by_k.png"])
        g.show_csv(CL_OUT / "kmeans_tuning_search.csv", caption="Grid: k=2..10 × init × n_init (54 configs)")
    elif algo == "gmm":
        g.show_images([CL_OUT / "gmm_metrics_by_k.png"])
        g.show_csv(CL_OUT / "gmm_tuning_search.csv", caption="Search")
        g.show_csv(CL_OUT / "gmm_stability.csv", caption="Stability")
        g.show_csv(CL_OUT / "gmm_seed_check.csv", caption="Seed check")
    else:
        g.show_images(sorted(CL_OUT.glob("dbscan_k_distance*.png")), cols=3)
        g.show_csv(CL_OUT / "dbscan_tuning_results.csv", caption="eps × min_samples grid")

# ------------------------------------------------------------------
# TAB 5: RUN CLUSTERING (optional buttons to run clustering scripts)
# ------------------------------------------------------------------
with tab_run:
    st.markdown("Run the team's clustering scripts in `src/clustering` (baseline/ and tuned/).")
    g.run_module("src.clustering.evaluation", label="Evaluate all 6 clustering models", key="clu_eval_btn")
    g.artifact_table([g.ART / f"{a}_{v}.joblib" for a in ALGOS for v in ("baseline", "tuned")])
    c1, c2, c3 = st.columns(3)
    with c1:
        g.run_module("src.clustering.baseline.model_a", label="K-Means baseline")
        g.run_module("src.clustering.tuned.model_a_tuned", label="K-Means tuning (~5 min)")
    with c2:
        g.run_module("src.clustering.baseline.model_b", label="GMM baseline")
        g.run_module("src.clustering.tuned.model_b_tuned", label="GMM tuning (~7 min)")
    with c3:
        g.run_module("src.clustering.baseline.model_c", label="DBSCAN baseline")
        g.run_module("src.clustering.tuned.model_c_tuned", ["--tune"], label="DBSCAN tuning (slow)")
        # Keep your existing final DBSCAN button line from the file right here