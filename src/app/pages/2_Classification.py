"""
Task B — Cancellation Classification page in the Streamlit GUI.

WHAT THIS PAGE DOES:
1. Predict cancellation: Lets the user enter a booking (or load a random unseen test booking),
   optionally auto-fill ADR using our Regression model, adjust the decision threshold, and
   predict the probability that the booking will be canceled (IsCanceled = 1).
2. Evaluation results: Shows the selected model (highest Validation F1), test metrics,
   baseline vs tuned bar chart, confusion matrix, and saved ROC/PR plots.
3. Hyperparameter tuning: Displays the 3-fold StratifiedGroupKFold GridSearchCV results.
4. Train / tune: Optional buttons to run the classification training/tuning scripts.
"""

# Add the app/ folder to Python's import path so "import gui_utils" always works
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Plotting, math/tables, and the Streamlit web UI library
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Shared GUI helpers (data loading, forms, model loading, styling)
import gui_utils as g

# Configure the browser tab title, icon, CSS styling, and sidebar status
g.page_setup("Cancellation Classification", "❌")

# Draw the top blue header banner explaining Task B
g.hero("❌ Task B — Cancellation Classification",
       "Predict whether a booking will be canceled (IsCanceled), immediately after the reservation is created.")

# Shortcuts to the saved classification models (artifacts/) and metrics/plots (outputs/)
CLS_ART = g.ART / "classification"
CLS_OUT = g.OUT / "classification"
MODELS = {"logistic": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest"}


def all_metrics():
    """Load and combine all saved validation metric CSVs (3 models × baseline & tuned)."""
    rows = []
    for m in MODELS:
        for variant, folder in [("baseline", "baseline"), ("tuned", "tuned")]:
            df = g.read_csv(CLS_OUT / folder / f"{m}_{variant}_metrics.csv")
            if df is not None:
                rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def selected_model(metrics):
    """Pick the winning classifier using the team's rule: highest validation F1 (tie-break: ROC-AUC)."""
    if metrics.empty:
        return None
    best = metrics.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
    return f"{best['model']}_{best['variant']}"


# Load all metrics once at page load and identify the winning model
metrics = all_metrics()
SELECTED = selected_model(metrics)

# Create the 4 main tabs on this page
tab_pred, tab_res, tab_tune, tab_train = st.tabs(
    ["🔮 Predict cancellation", "📈 Evaluation results", "🎛️ Hyperparameter tuning", "⚙️ Train / tune"]
)


# ------------------------------------------------------------------
# CROSS-TASK HELPER: Connects Task A (Regression) to Task B (Classification)
# ------------------------------------------------------------------
def fill_adr_from_regression():
    """Callback: use the deployed XGBoost ADR model to estimate ADR and auto-fill the form."""
    booking = g.booking_from_state("cls_")
    # Classification doesn't use CustomerType, but Regression needs it — fill with the most common value
    booking["CustomerType"] = g.most_frequent("CustomerType")
    st.session_state["cls_adr"] = round(g.predict_adr(booking), 2)
    st.session_state["cls_adr_note"] = True


# ------------------------------------------------------------------
# TAB 1: PREDICT CANCELLATION (live inference with adjustable threshold)
# ------------------------------------------------------------------
with tab_pred:
    # Find all saved classification .joblib files on disk
    available = sorted(p.stem for p in CLS_ART.glob("*.joblib"))
    if not available:
        st.error("No classification artifacts found. Use the *Train / tune* tab first.")
    else:
        c1, c2 = st.columns([2, 1])

        # Pre-select the winning classifier (highest validation F1) by default
        default = available.index(SELECTED) if SELECTED in available else 0
        choice = c1.selectbox(
            "Saved model pipeline", available, index=default,
            format_func=lambda s: s.replace("_", " ") + (" ⭐ selected" if s == SELECTED else ""),
        )

        # Slider lets the user change the cutoff probability (default 0.50)
        # Lower threshold = catch more cancellations (higher recall); higher = fewer false alarms
        threshold = c2.slider("Decision threshold on P(cancel)", 0.05, 0.95, 0.50, 0.05)

        b1, b2 = st.columns(2)
        with b1:
            # Button to auto-fill a real unseen booking from the held-out TEST split
            g.random_example_button("cls_", "classification")
        with b2:
            # Optional button to chain our Regression model into the Classification form
            if (g.REG_ART / f"{g.SELECTED_REGRESSION}.joblib").exists():
                st.button("💲 Fill ADR with the regression model's prediction",
                          on_click=fill_adr_from_regression, key="cls_fill_adr",
                          help="Uses the deployed ADR model (XGBoost tuned) on the details entered below.")
                if st.session_state.pop("cls_adr_note", False):
                    st.caption(f"ADR set to {st.session_state['cls_adr']:.2f} by the regression model.")

        # Draw the classification booking form (includes ADR & DepositType, hides CustomerType)
        with st.form("cls_form"):
            g.booking_form("cls_", include_adr=True, include_deposit=True,
                           include_customer_type=False, show_week=True)
            submitted = st.form_submit_button("Predict cancellation", type="primary", width="stretch")

        if submitted:
            # 1. Load the saved artifact dict containing the fitted pipeline and its exact 21 feature names
            art = g.load_artifact(CLS_ART / f"{choice}.joblib")
            pipe, features = art["pipeline"], art["features"]

            # 2. Build a 1-row DataFrame in the exact column order the classifier expects
            X = pd.DataFrame([g.booking_from_state("cls_")])[features]

            # 3. Predict cancellation probability P(IsCanceled = 1) and apply the chosen threshold
            prob = float(pipe.predict_proba(X)[0, 1])
            label = int(prob >= threshold)

            # 4. Display the verdict box, colored risk badge, probability metric, and test comparison
            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                verdict = "WILL BE CANCELED" if label else "WILL NOT BE CANCELED"
                g.result_box(f"Prediction: {verdict}",
                             f"P(cancel) = {prob:.1%} · threshold {threshold:.2f} · model {choice}")
                st.markdown(g.risk_badge(prob), unsafe_allow_html=True)
            c2.metric("P(IsCanceled = 1)", f"{prob:.1%}")

            # If a random test booking was loaded, show whether the prediction was right or wrong
            ex = st.session_state.get("cls_example")
            if ex:
                actual = "Canceled" if ex["IsCanceled"] else "Kept"
                c3.metric("Actual (test)", actual, help="True outcome of the loaded test booking",
                          delta="correct" if ex["IsCanceled"] == label else "wrong",
                          delta_color="normal" if ex["IsCanceled"] == label else "inverse")

            # Visual probability bar from 0% to 100%
            st.progress(prob)

            # Collapsible table showing the exact 21 features sent into the pipeline
            with st.expander("Model input row"):
                st.dataframe(X, width="stretch")

# ------------------------------------------------------------------
# TAB 2: EVALUATION RESULTS (validation table, test scores, confusion matrix, plots)
# ------------------------------------------------------------------
with tab_res:
    if SELECTED:
        # Show the winning model's headline validation metrics
        best = metrics.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
        st.markdown("### ⭐ Selected classifier (criterion: validation F1, tie-break ROC-AUC)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Model", f"{MODELS[best['model']]} ({best['variant']})")
        c2.metric("Val F1", f"{best['f1']:.4f}")
        c3.metric("Val ROC-AUC", f"{best['roc_auc']:.4f}")
        c4.metric("Val accuracy", f"{best['accuracy']:.4f}")
        c5.metric("CV F1", f"{best['cv_f1_mean']:.4f} ± {best['cv_f1_std']:.4f}")

        # Show the one-time held-out test set evaluation (if saved)
        test = g.read_json(CLS_OUT / "tuned" / f"{best['model']}_test_metrics.json")
        if test and best["variant"] == "tuned":
            st.markdown("**Final held-out test performance** (refit on train+validation, evaluated once)")
            st.dataframe(pd.DataFrame([test]), width="stretch", hide_index=True)

    # Full validation comparison table + baseline vs tuned F1 bar chart
    st.markdown("### All models — baseline and tuned (validation split)")
    if not metrics.empty:
        cols = ["model", "variant", "cv_f1_mean", "cv_f1_std", "accuracy", "precision", "recall",
                "f1", "roc_auc", "average_precision", "train_f1", "train_seconds", "TN", "FP", "FN", "TP"]
        st.dataframe(metrics[cols], width="stretch", hide_index=True)

        fig, ax = plt.subplots(figsize=(9, 3.8))
        pivot = metrics.pivot_table(index="model", columns="variant", values="f1")
        pivot.plot.bar(ax=ax, color=["#8DA0CB", "#4C72B0"])
        ax.set(title="Validation F1: baseline vs tuned", ylabel="F1", ylim=(0.5, 0.85))
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)

        # Interactive 2x2 Confusion Matrix (TN, FP, FN, TP) for any selected model
        st.markdown("### Confusion matrix (validation)")
        pick = st.selectbox("Model / variant", [f"{r.model}_{r.variant}" for r in metrics.itertuples()])
        r = metrics[(metrics["model"] + "_" + metrics["variant"]) == pick].iloc[0]
        cm = pd.DataFrame([[r.TN, r.FP], [r.FN, r.TP]],
                          index=["Actual 0 (kept)", "Actual 1 (canceled)"],
                          columns=["Predicted 0", "Predicted 1"])
        st.dataframe(cm, width="content")
    else:
        st.info("No metrics yet.")

    # Saved confusion matrix, ROC curve, and Precision-Recall curve PNGs
    st.markdown("### Figures (confusion matrix, ROC, precision-recall)")
    pngs = sorted((CLS_OUT / "baseline").glob("*.png")) + sorted((CLS_OUT / "tuned").glob("*.png"))
    if pngs:
        names = sorted({p.name.rsplit("_", 1)[0].replace("_precision", "") for p in pngs})
        prefix = st.selectbox("Figure set", names)
        g.show_images([p for p in pngs if p.name.startswith(prefix)], cols=3)
    else:
        st.info("Plots are saved when the training scripts run with plots enabled.")
    with st.expander("Split summary (group-aware, stratified)"):
        g.show_csv(CLS_OUT / "split_summary.csv")

# ------------------------------------------------------------------
# TAB 3: HYPERPARAMETER TUNING (GridSearchCV results)
# ------------------------------------------------------------------
with tab_tune:
    st.markdown("GridSearchCV with 3-fold **StratifiedGroupKFold** on the training split, scoring = F1.")
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="cls_tune_model")
    g.show_json(CLS_OUT / "tuned" / f"{model}_search_space.json", caption="Search space")
    g.show_json(CLS_OUT / "tuned" / f"{model}_tuned_parameters.json", caption="Best configuration")
    g.show_csv(CLS_OUT / "tuned" / f"{model}_baseline_vs_tuned.csv", caption="Baseline vs tuned")
    grid = g.read_csv(CLS_OUT / "tuned" / f"{model}_grid_search.csv")
    if grid is not None:
        keep = [c for c in grid.columns if c.startswith("param_")] + [
            "mean_test_score", "std_test_score", "rank_test_score", "mean_fit_time"]
        st.markdown("**All grid-search configurations**")
        st.dataframe(grid[keep].sort_values("rank_test_score"), width="stretch", hide_index=True)

# ------------------------------------------------------------------
# TAB 4: TRAIN / TUNE (optional buttons to re-run classification scripts)
# ------------------------------------------------------------------
with tab_train:
    st.markdown("Run the team's training scripts. Each saves its pipeline to `artifacts/classification/` "
                "and metrics/plots to `outputs/classification/`.")
    g.artifact_table([CLS_ART / f"{m}_{s}.joblib" for m in MODELS for s in ("baseline", "tuned")])
    st.markdown("**Baselines**")
    c1, c2, c3 = st.columns(3)
    with c1:
        g.run_module("src.classification.baseline.model_a", label="Logistic baseline")
    with c2:
        g.run_module("src.classification.baseline.model_b", label="Decision Tree baseline")
    with c3:
        g.run_module("src.classification.baseline.model_c", label="Random Forest baseline")
    st.markdown("**Hyperparameter tuning** (add final test evaluation only for the selected model)")
    eval_test = st.checkbox("Also refit on train+validation and evaluate the held-out test set once (--eval-test)")
    args = ["--eval-test"] if eval_test else []
    c1, c2, c3 = st.columns(3)
    with c1:
        g.run_module("src.classification.tuned.model_a_tuned", args, label="Tune Logistic")
    with c2:
        g.run_module("src.classification.tuned.model_b_tuned", args, label="Tune Decision Tree")
    with c3:
        g.run_module("src.classification.tuned.model_c_tuned", args, label="Tune Random Forest")