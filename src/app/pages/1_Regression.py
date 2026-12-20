"""
Task A — ADR Regression page in the Streamlit GUI (backed by src/regression/).

WHAT THIS PAGE DOES:
1. Predict ADR: Lets the user enter a booking (or load a random unseen test booking)
   and predicts its nightly rate using the saved .joblib pipelines in artifacts/regression/.
2. Evaluation results: Shows the deployed model's scores, baseline vs tuned tables, and plots.
3. Hyperparameter tuning: Displays the CV search spaces and best settings per model.
4. Build / train: Optional buttons to rebuild the saved .joblib pipelines or re-run evaluation.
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

# Shared GUI helpers (also adds src/regression/ to sys.path so .joblib pipelines load cleanly)
import gui_utils as g  # also puts src/regression on sys.path

# Configure the browser tab title, icon, CSS styling, and sidebar status
g.page_setup("ADR Regression", "💲")

# Draw the top blue header banner explaining Task A
g.hero("💲 Task A — ADR Regression",
       "Predict the Average Daily Rate of a booking at reservation time, before the price is finalised.")

# Shortcuts to the regression artifacts folder, model display names, and the winning model
REG_ART = g.REG_ART
MODELS = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "xgboost": "XGBoost (Tweedie 1.5)"}
SELECTED = g.SELECTED_REGRESSION  # ADR_Selected_Model_Config.json: lowest validation RMSE

# Create the 4 main tabs on this page
tab_pred, tab_res, tab_tune, tab_train = st.tabs(
    ["🔮 Predict ADR", "📈 Evaluation results", "🎛️ Hyperparameter tuning", "⚙️ Build / train"]
)

# ------------------------------------------------------------------
# TAB 1: PREDICT ADR (live inference using saved .joblib pipelines)
# ------------------------------------------------------------------
with tab_pred:
    # Find all saved ADR pipeline .joblib files on disk (e.g., 3 baseline + 3 tuned = 6 models)
    available = sorted(p.stem for p in REG_ART.glob("ADR_*_Pipeline.joblib"))
    if not available:
        st.error("No ADR pipelines found. Use the *Build / train* tab (or run "
                 "`python -m app.build_adr_artifacts`).")
    else:
        c1, c2 = st.columns([2, 1])

        # Pre-select the winning model (XGBoost Tuned) by default in the dropdown
        default = available.index(SELECTED) if SELECTED in available else 0
        choice = c1.selectbox(
            "Saved model pipeline", available, index=default,
            format_func=lambda s: s.replace("ADR_", "").replace("_Pipeline", "").replace("_", " ")
            + (" ⭐ selected" if s == SELECTED else ""),
        )

        # Toggle to also show a side-by-side bar chart of all 6 saved models on the same booking
        compare = c2.toggle("Also compare all saved models", value=True)

        # Button that fills the form with a real, unseen booking from the held-out TEST split
        g.random_example_button("reg_", "regression")

        # Draw the 19-feature booking input form inside st.form so it only predicts on button click
        with st.form("reg_form"):
            g.booking_form("reg_")
            submitted = st.form_submit_button("Predict ADR", type="primary", width="stretch")

        if submitted:
            # 1. Read form inputs and format them into a 1-row DataFrame matching the 19 training features
            booking = g.booking_from_state("reg_")
            X = g.adr_input_frame(booking)

            # 2. Run the chosen saved .joblib pipeline (preprocessor + model) to predict ADR
            pred = g.predict_adr(booking, choice)

            # 3. Calculate total stay cost (predicted nightly rate × total nights)
            nights = booking["StaysInWeekendNights"] + booking["StaysInWeekNights"]
            sub = f"per night · ≈ {pred * nights:,.2f} for {nights} night(s)" if nights else "per night"

            # 4. If a random test booking was loaded, also show the real ADR and prediction error
            ex = st.session_state.get("reg_example")
            c1, c2 = st.columns([2, 1])
            with c1:
                g.result_box(f"Predicted ADR: {pred:,.2f}", sub)
            if ex:
                c2.metric("Actual ADR of this test booking", f"{ex['ADR']:,.2f}",
                          delta=f"error {pred - ex['ADR']:+,.2f}", delta_color="off")

            # 5. If "compare" is ON, run ALL saved pipelines on this booking and plot a horizontal bar chart
            if compare:
                preds = pd.Series({name.replace("ADR_", "").replace("_Pipeline", "").replace("_", " "):
                                   g.predict_adr(booking, name) for name in available})
                fig, ax = plt.subplots(figsize=(9, 3.2))
                # Highlight the selected XGBoost Tuned bar in darker blue
                colors = ["#3a6fd8" if "xgboost Tuned" in n else "#9db5e8" for n in preds.index]
                preds.plot.barh(ax=ax, color=colors)
                if ex:
                    # Draw a red dashed vertical line at the true ADR so you can see which model was closest
                    ax.axvline(ex["ADR"], color="#d0453b", ls="--", label="actual ADR")
                    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
                for i, v in enumerate(preds):
                    ax.text(v, i, f" {v:,.1f}", va="center")
                ax.set(xlabel="Predicted ADR", title="All saved models")
                fig.tight_layout()
                st.pyplot(fig)

            # Collapsible table showing the exact 19 raw features sent into the pipeline
            with st.expander("Model input row (19 source features)"):
                st.dataframe(X, width="stretch")

# ------------------------------------------------------------------
# TAB 2: EVALUATION RESULTS (pre-saved validation & test tables/plots)
# ------------------------------------------------------------------
with tab_res:
    # Load the official selected model summary (XGBoost Tuned) and show its headline KPIs
    cfg = g.read_json(g.ADR_FINAL / "Final_Comparison" / "ADR_Selected_Model_Config.json")
    if cfg:
        st.markdown("### ⭐ Deployed regression model")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", f"{cfg['Selected_Model']} ({cfg['Configuration']})")
        c2.metric("Validation RMSE", f"{cfg['Validation_RMSE']:.3f}")
        c3.metric("Validation MAE", f"{cfg['Validation_MAE']:.3f}")
        c4.metric("Validation R²", f"{cfg['Validation_R2']:.4f}")
        st.markdown(f"**Selection criterion:** {cfg['Selection_Metric']} on the {cfg['Selection_Data']}.")
        st.markdown("\n".join(f"- {x}" for x in cfg["Selection_Justification"]))
        st.caption(cfg.get("Selection_Tradeoff", ""))

    # Display the evaluation summary CSVs and plots generated by src/regression/evaluation.py
    st.markdown("### 📊 Evaluation — all models, validation and test (`src/regression/evaluation.py`)")
    ev = g.show_csv(g.OUT / "regression" / "ADR_Evaluation_Summary.csv")
    if ev is None:
        g.run_module("src.regression.evaluation", label="Run the regression evaluation")
    g.show_csv(g.OUT / "regression" / "ADR_Baseline_vs_Tuned.csv", caption="Improvement from tuning")
    g.show_images([g.OUT / "regression" / "ADR_Validation_Metrics.png"], cols=1)
    g.show_images([g.OUT / "regression" / "ADR_Selected_Actual_vs_Predicted.png",
                   g.OUT / "regression" / "ADR_Selected_Residuals.png"])

    # Display the team's one-time held-out test evaluation and baseline-vs-tuned comparison tables
    st.markdown("### Team's one-time test evaluation (baseline vs tuned, all models)")
    g.show_csv(g.ADR_FINAL / "Test_Evaluation" / "ADR_Final_Test_Results.csv")
    st.markdown("### Baseline vs tuned (validation)")
    g.show_csv(g.ADR_FINAL / "Final_Comparison" / "ADR_Final_Baseline_vs_Tuned.csv")
    g.show_csv(g.ADR_FINAL / "Final_Comparison" / "ADR_Final_Tuning_Improvement.csv", caption="Tuning improvement")
    st.markdown("### Rebuilt artifacts — validation check")
    g.show_csv(REG_ART / "ADR_Artifact_Validation_Check.csv")

    # Display saved comparison, test, error-tolerance, and baseline diagnostic plots
    st.markdown("### Figures")
    g.show_images(sorted((g.ADR_FINAL / "Final_Comparison").glob("*.png"))
                  + sorted((g.ADR_FINAL / "Test_Evaluation").glob("*.png")))
    with st.expander("Error-tolerance analysis"):
        g.show_csv(g.ADR_FINAL / "Tolerance_Analysis" / "ADR_Absolute_Tolerance_Results.csv")
        g.show_images(sorted((g.ADR_FINAL / "Tolerance_Analysis").glob("*.png")))
    with st.expander("Baseline diagnostics (actual vs predicted, residuals)"):
        g.show_images(sorted(g.ADR_DIAG.glob("ADR_*_Actual_vs_Predicted.png"))
                      + sorted(g.ADR_DIAG.glob("ADR_*_Residuals.png")), cols=3)

# ------------------------------------------------------------------
# TAB 3: HYPERPARAMETER TUNING (CV search results from tune_adr_models.py)
# ------------------------------------------------------------------
with tab_tune:
    st.markdown("Search spaces, optimisation metric (RMSE with GroupKFold CV on the training split) "
                "and best configurations, from `tune_adr_models.py`.")
    # Let the user pick which model family's tuning history to inspect
    model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="reg_tune_model")
    sub_dirs = {
        "decision_tree": ["decision_tree"],
        "random_forest": ["random_forest", "random_forest_focused"],
        "xgboost": ["xgboost_focused", "xgboost_extended"],
    }[model]
    for sd in sub_dirs:
        d = g.ADR_FINAL / "Tuning" / sd
        if not d.exists():
            continue
        st.markdown(f"#### {sd}")
        for js in sorted(d.glob("*Hyperparameters.json")):
            g.show_json(js, caption=js.name)
        for cs in sorted(d.glob("*Baseline_vs_*.csv")) + sorted(d.glob("*Three_Stage*.csv")):
            g.show_csv(cs, caption=cs.name)
        cv = sorted(d.glob("*CV_Search_Results.csv"))
        if cv:
            with st.expander(f"All CV search results ({cv[0].name})"):
                g.show_csv(cv[0])

# ------------------------------------------------------------------
# TAB 4: BUILD / TRAIN (optional buttons to rebuild .joblib artifacts)
# ------------------------------------------------------------------
with tab_train:
    st.markdown(
        "Models A, B, C are in `src/regression/baseline/models.py` (untuned) and "
        "`src/regression/tuned/models_tuned.py` (best configurations from the team's searches). "
        "The buttons refit them on the training split only — no new search, no test data."
    )
    # Show which of the 6 .joblib pipelines exist on disk and their file sizes
    g.artifact_table([REG_ART / f"ADR_{m}_{c}_Pipeline.joblib" for m in MODELS for c in ("Baseline", "Tuned")])
    c1, c2 = st.columns(2)
    with c1:
        g.run_module("app.build_adr_artifacts", ["--model", "xgboost", "--config", "Tuned"],
                     label="Build selected model (XGBoost tuned, ~5 s)")
    with c2:
        g.run_module("app.build_adr_artifacts",
                     label="Build all 6 ADR pipelines (~2-3 min)")
    # (Keep your existing final g.run_module("src.regression.evaluation", ...) line right here)