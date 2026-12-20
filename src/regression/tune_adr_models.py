"""All ADR tuning, PCA experiments, model selection and final evaluation.

Use --help for stages. Every stage is explicit; no test is used in tuning.
Existing results are never overwritten. Use --stage summary to view them.
"""
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, GridSearchCV, RandomizedSearchCV, cross_val_score
from adr_preprocessing import (
    ROOT, FINAL_DIR, RANDOM_STATE, INDEX_COLUMN, FEATURES, EXCLUDED_ROW_INDEX,
    load_source, load_final_split, get_partition, build_adr_preprocessor,
    read_processed, verify_processed,
)
from train_adr_baselines import (
    BASELINE_DIR, BASELINE_PATH, MODEL_NAMES, create_model, calculate_metrics,
    add_gaps, write_json, protect_output,
)

TUNING_DIR = FINAL_DIR / "Tuning"
CACHE_DIR = TUNING_DIR / "_Pipeline_Cache"
PCA_DIR = FINAL_DIR / "PCA"
PCA_MODEL_DIR = PCA_DIR / "Model_Comparison"
COMPARISON_DIR = FINAL_DIR / "Final_Comparison"
TEST_DIR = FINAL_DIR / "Test_Evaluation"
TOLERANCE_DIR = FINAL_DIR / "Tolerance_Analysis"
SCORING = "neg_root_mean_squared_error"  # sklearn maximizes scores, so negate RMSE.

# Original search spaces: no new parameters or experiments are introduced.
SEARCHES = {
    "decision_tree": ("decision_tree", "Tuned", 5, None, {
        "max_depth": [5, 10, 15, 20, 30, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [None, 0.5, "sqrt"],
    }),
    "random_forest": ("random_forest", "Tuned", 5, 30, {
        "n_estimators": [50, 100, 200, 300],
        "max_depth": [10, 15, 20, 30, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [1.0, 0.7, 0.5, "sqrt"],
        "max_samples": [None, 0.7, 0.9],
    }),  # Earlier randomized search, not the selected Random Forest.
    "random_forest_focused": ("random_forest", "Focused", 3, None, {
        "n_estimators": [100, 150, 200],
    }),
    "xgboost_focused": ("xgboost", "Focused", 3, None, {
        "n_estimators": [100, 200, 300], "learning_rate": [0.1, 0.3], "max_depth": [4, 6],
    }),
    "xgboost_extended": ("xgboost", "Extended", 3, None, {
        "n_estimators": [300, 500, 700], "learning_rate": [0.1, 0.2], "max_depth": [6, 8],
    }),
}

# These are the configurations previously retained before the test evaluation.
SELECTED_RUNS = {
    "decision_tree": "decision_tree",
    "random_forest": "random_forest_focused",
    "xgboost": "xgboost_extended",
}


# The approved best configurations recorded in the original experiments.
# Check saved artifacts before the final test; do not silently switch versions.
APPROVED_PARAMETERS = {
    "decision_tree": {"max_depth": None, "max_features": None,
                      "min_samples_leaf": 5, "min_samples_split": 20},
    "random_forest": {"n_estimators": 200, "max_features": 1.0,
                      "min_samples_leaf": 1, "min_samples_split": 2, "max_depth": None},
    "xgboost": {"n_estimators": 500, "learning_rate": 0.2, "max_depth": 6,
                "objective": "reg:tweedie", "tweedie_variance_power": 1.5},
}


def verify_saved_model(name, model, tuned=False):
    """Check model identity and the approved configuration before testing."""
    if tuned:
        assert list(model.named_steps) == ["preprocessor", "model"]
        assert list(model.feature_names_in_) == FEATURES
        assert model.memory is None
        model = model.named_steps["model"]
        expected = APPROVED_PARAMETERS[name]
    else:
        # Compare with the original baseline estimator, including its seed.
        expected = create_model(name).get_params()
    actual = model.get_params()
    for key, value in expected.items():
        other = actual[key]
        # NaN is a legitimate XGBoost missing-value setting.
        if isinstance(value, float) and np.isnan(value):
            assert isinstance(other, (float, np.floating)) and np.isnan(other)
        else:
            assert other == value, f"{name}: unexpected {key}: {other!r}"
    assert model.n_features_in_ == 390
    assert actual["random_state"] == RANDOM_STATE


def run_path(run, kind, extension):
    """Keep existing tuning artifact paths and suffixes compatible."""
    tag = SEARCHES[run][1]
    return TUNING_DIR / run / f"ADR_{tag}_{kind}.{extension}"


def load_data():
    """Load raw training and validation inputs; preprocessing is done in CV."""
    df = load_source()
    split = load_final_split(df)
    X_train, y_train, groups = get_partition(df, split, "train")
    X_val, y_val, _ = get_partition(df, split, "validation")
    assert len(X_train) == 55423 and len(X_val) == 11934
    return X_train, X_val, y_train, y_val, groups, X_val.index.to_numpy()


def create_pipeline(model):
    """Fit preprocessing separately inside each fold; cache repeated work."""
    preprocessor = build_adr_preprocessor().set_params(sparse_threshold=0)
    memory = joblib.Memory(location=str(CACHE_DIR), verbose=0)
    return Pipeline([("preprocessor", preprocessor), ("model", model)], memory=memory)


def create_cv(X_train, y_train, groups, n_splits=5):
    """Return fixed GroupKFold splits with no exact-record group overlap."""
    folds = list(GroupKFold(n_splits=n_splits).split(X_train, y_train, groups=groups))
    for train, val in folds:
        assert set(groups[train]).isdisjoint(groups[val])
    return folds


def baseline_record(name):
    table = pd.read_csv(BASELINE_PATH)
    row = table.loc[table["Model"].eq(name)]
    assert len(row) == 1
    return row.iloc[0].to_dict()


def tuned_record(run):
    table = pd.read_csv(run_path(run, "Results", "csv"))
    assert len(table) == 1
    return table.iloc[0].to_dict()


def tune(run):
    """Run one of the five original searches and save the best CV pipeline."""
    name, tag, n_folds, n_iter, grid = SEARCHES[run]
    destination = TUNING_DIR / run
    baseline = baseline_record(name)
    # Prevent further tuning after final test evaluation using these artifacts.
    if (TEST_DIR / "ADR_Final_Test_Results.csv").exists():
        raise RuntimeError("Final test already evaluated. Use --stage summary; freeze model selection.")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Existing results protected: {destination}")
    X_train, X_val, y_train, y_val, groups, val_ids = load_data()
    model = create_model(name)
    # The focused and extended XGBoost searches explicitly set their starting settings.
    if run == "xgboost_focused":
        model.set_params(n_estimators=100, learning_rate=0.3, max_depth=6)
    if run == "xgboost_extended":
        previous = tuned_record("xgboost_focused")
        model.set_params(n_estimators=300, learning_rate=0.1, max_depth=6)
    pipeline = create_pipeline(model)
    folds = create_cv(X_train, y_train, groups, n_folds)
    parameters = {f"model__{key}": values for key, values in grid.items()}
    settings = dict(estimator=pipeline, scoring=SCORING, cv=folds, n_jobs=1,
                    verbose=2, refit=True, return_train_score=True, error_score="raise")
    # The first RF experiment used RandomizedSearchCV; the rest used GridSearchCV.
    search = (GridSearchCV(param_grid=parameters, **settings) if n_iter is None
              else RandomizedSearchCV(param_distributions=parameters, n_iter=n_iter,
                                      random_state=RANDOM_STATE, **settings))
    # In the original broad searches, baseline CV was measured separately.
    baseline_cv = None
    if run in ("decision_tree", "random_forest"):
        baseline_cv = float(-cross_val_score(pipeline, X_train, y_train, cv=folds,
                           scoring=SCORING, n_jobs=1, error_score="raise").mean())
    start = time.perf_counter()
    search.fit(X_train, y_train)  # External validation is not involved.
    search_time = time.perf_counter() - start
    best = search.best_estimator_.set_params(memory=None)  # Portable saved pipeline.
    cv_results = pd.DataFrame(search.cv_results_)
    cv_results["Mean_CV_RMSE"] = -cv_results["mean_test_score"]
    cv_results["Mean_Train_RMSE"] = -cv_results["mean_train_score"]
    cv_results["CV_RMSE_Std"] = cv_results["std_test_score"]
    cv_results = cv_results.sort_values("rank_test_score")

    def cv_score(**params):
        # Find the reference configuration within the same search and folds.
        match = pd.Series(True, index=cv_results.index)
        for key, value in params.items():
            match &= cv_results[f"param_model__{key}"].eq(value)
        return float(cv_results.loc[match, "Mean_CV_RMSE"].item())

    if run == "random_forest_focused":
        baseline_cv = cv_score(n_estimators=100)
    elif run == "xgboost_focused":
        baseline_cv = cv_score(n_estimators=100, learning_rate=0.3, max_depth=6)
    elif run == "xgboost_extended":
        repeated = cv_score(n_estimators=300, learning_rate=0.1, max_depth=6)
        assert np.isclose(repeated, previous["Best_CV_RMSE"], atol=1e-6, rtol=0), "Previous CV differs."
        baseline_cv = float(previous["Baseline_CV_RMSE"])
    params = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
    val_pred = best.predict(X_val)
    row = add_gaps({
        "Model": run, "Search_Method": type(search).__name__, "CV_Folds": n_folds,
        "Optimization_Metric": "RMSE", "Configurations_Tested": len(cv_results),
        "Training_Rows": len(X_train), "Validation_Rows": len(X_val),
        "Processed_Features": best.named_steps["model"].n_features_in_,
        "Baseline_CV_RMSE": baseline_cv, "Best_CV_RMSE": -search.best_score_,
        "Best_CV_RMSE_Std": search.cv_results_["std_test_score"][search.best_index_],
        "Search_Time_Seconds": search_time, "Training_Time_Seconds": search.refit_time_,
        **calculate_metrics(y_train, best.predict(X_train), "Train"),
        **calculate_metrics(y_val, val_pred, "Validation"),
    })
    protect_output(destination)
    cv_file = "ADR_CV_Search_Results.csv" if tag == "Tuned" else f"ADR_{tag}_CV_Search_Results.csv"
    cv_results.to_csv(destination / cv_file, index=False)
    joblib.dump(best, run_path(run, "Pipeline", "joblib"))
    pd.DataFrame([row]).to_csv(run_path(run, "Results", "csv"), index=False)
    hyper_file = "ADR_Best_Hyperparameters.json" if tag == "Tuned" else f"ADR_{tag}_Hyperparameters.json"
    write_json(destination / hyper_file, {
        "model": name, "search_method": type(search).__name__, "cv_folds": n_folds,
        "search_space": parameters, "randomized_trials": n_iter, "random_state": RANDOM_STATE,
        "scoring": SCORING, "best_hyperparameters": params, "best_cv_rmse": -search.best_score_,
        "excluded_training_row": EXCLUDED_ROW_INDEX, "prediction_clipping": False,
    })
    write_json(destination / "ADR_Effective_Model_Parameters.json", best.named_steps["model"].get_params())
    pd.DataFrame({INDEX_COLUMN: val_ids, "Actual_ADR": y_val, "Predicted_ADR": val_pred,
                  "Residual": y_val - val_pred}).to_csv(run_path(run, "Validation_Predictions", "csv"), index=False)
    comparison = pd.DataFrame([
        {"Metric": key, "Baseline": baseline[key], tag: value, "Change": value - baseline[key]}
        for key, value in row.items()
        if key.startswith(("Train_", "Validation_")) and key in baseline and isinstance(value, (int, float, np.number))
    ])
    comparison.to_csv(destination / f"ADR_Baseline_vs_{tag}.csv", index=False)
    print("Best parameters:", params, "\nBest CV RMSE:", -search.best_score_)
    print(comparison.to_string(index=False))
    print("Test set not evaluated.")


def pca_analysis():
    """Measure explained variance using only the final processed training data."""
    X_train, _, _ = read_processed("train")
    pca = PCA(svd_solver="full").fit(X_train)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    rows = []
    for threshold in (0.90, 0.95, 0.99):
        n = int(np.searchsorted(cumulative, threshold) + 1)
        rows.append({"Target_Variance_Percent": 100 * threshold, "Original_Features": X_train.shape[1],
                     "Required_Components": n, "Retained_Variance_Percent": 100 * cumulative[n-1],
                     "Removed_Dimensions": X_train.shape[1] - n,
                     "Dimensionality_Reduction_Percent": 100 * (1 - n / X_train.shape[1])})
    if (PCA_DIR / "ADR_PCA_Threshold_Comparison.csv").exists():
        raise FileExistsError("Existing PCA analysis protected.")
    PCA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PCA_DIR / "ADR_PCA_Threshold_Comparison.csv", index=False)
    pd.DataFrame({"Principal_Component": np.arange(1, len(cumulative) + 1),
                  "Explained_Variance": pca.explained_variance_,
                  "Explained_Variance_Ratio": pca.explained_variance_ratio_,
                  "Cumulative_Variance_Percent": cumulative * 100}).to_csv(
                      PCA_DIR / "ADR_PCA_Component_Variance.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def pca_models():
    """Compare 28 and 80 components against the selected RF and XGBoost."""
    if (TEST_DIR / "ADR_Final_Test_Results.csv").exists():
        raise RuntimeError("Final test already evaluated; do not change model selection.")
    X_train, X_val, y_train, y_val, _, val_ids = load_data()
    protect_output(PCA_MODEL_DIR)
    rows, comparisons = [], []
    predictions = pd.DataFrame({INDEX_COLUMN: val_ids, "Actual_ADR": y_val})
    for name in ("random_forest", "xgboost"):
        run = SELECTED_RUNS[name]
        original = joblib.load(run_path(run, "Pipeline", "joblib"))
        verify_saved_model(name, original, tuned=True)
        reference = tuned_record(run)
        rows.append({**reference, "Model": name, "Representation": "Without PCA",
                     "Input_Dimensions": 390, "Retained_Variance_Percent": 100.0})
        for n_components in (28, 80):
            # Reuse the exact tuned parameters, but fit cloned steps from scratch.
            pipeline = Pipeline([
                ("preprocessor", clone(original.named_steps["preprocessor"]).set_params(sparse_threshold=0)),
                ("pca", PCA(n_components=n_components, svd_solver="full")),
                ("model", clone(original.named_steps["model"])),
            ])
            start = time.perf_counter()
            pipeline.fit(X_train, y_train)
            elapsed = time.perf_counter() - start
            val_pred = pipeline.predict(X_val)
            retained = 100 * pipeline.named_steps["pca"].explained_variance_ratio_.sum()
            assert retained >= {28: 95.0, 80: 99.0}[n_components] - 1e-6
            row = {"Model": name, "Representation": f"PCA {n_components}",
                   "Input_Dimensions": n_components, "Retained_Variance_Percent": retained,
                   "Dimensionality_Reduction_Percent": 100 * (1 - n_components / 390),
                   "Training_Time_Seconds": elapsed,
                   **calculate_metrics(y_train, pipeline.predict(X_train), "Train"),
                   **calculate_metrics(y_val, val_pred, "Validation")}
            rows.append(row)
            comparisons.append({"Model": name, "PCA_Components": n_components,
                                "Retained_Variance_Percent": retained,
                                "Without_PCA_RMSE": reference["Validation_RMSE"],
                                "With_PCA_RMSE": row["Validation_RMSE"],
                                "RMSE_Improvement_Percent": 100 * (1 - row["Validation_RMSE"] / reference["Validation_RMSE"]),
                                "Without_PCA_MAE": reference["Validation_MAE"], "With_PCA_MAE": row["Validation_MAE"],
                                "Without_PCA_R2": reference["Validation_R2"], "With_PCA_R2": row["Validation_R2"]})
            predictions[f"{name}_PCA_{n_components}"] = val_pred
            joblib.dump(pipeline, PCA_MODEL_DIR / f"ADR_{name}_PCA_{n_components}.joblib")
    table = pd.DataFrame(rows)
    table.to_csv(PCA_MODEL_DIR / "ADR_PCA_Model_Results.csv", index=False)
    pd.DataFrame(comparisons).to_csv(PCA_MODEL_DIR / "ADR_PCA_Comparison.csv", index=False)
    predictions.to_csv(PCA_MODEL_DIR / "ADR_PCA_Validation_Predictions.csv", index=False)
    print(table[["Model", "Representation", "Validation_RMSE", "Validation_R2"]].to_string(index=False))


def compare_models():
    """Freeze the final decision using validation RMSE, before opening test."""
    if (TEST_DIR / "ADR_Final_Test_Results.csv").exists():
        raise RuntimeError("Final test already evaluated. Existing selection must remain frozen.")
    rows = []
    improvements = []
    for name, run in SELECTED_RUNS.items():
        base, tuned = baseline_record(name), tuned_record(run)
        verify_saved_model(name, joblib.load(run_path(run, "Pipeline", "joblib")), tuned=True)
        for config, record in (("Baseline", base), ("Tuned", tuned)):
            rows.append({**record, "Model": MODEL_NAMES[name], "Model_Key": name,
                         "Configuration": config, "Feature_Representation": "Without PCA", "Input_Dimensions": 390})
        improvements.append({"Model": MODEL_NAMES[name],
                             "MAE_Improvement_Percent": 100 * (1 - tuned["Validation_MAE"] / base["Validation_MAE"]),
                             "RMSE_Improvement_Percent": 100 * (1 - tuned["Validation_RMSE"] / base["Validation_RMSE"]),
                             "R2_Change": tuned["Validation_R2"] - base["Validation_R2"]})
    table = pd.DataFrame(rows).sort_values("Validation_RMSE")
    pca = pd.read_csv(PCA_MODEL_DIR / "ADR_PCA_Model_Results.csv")
    winner = table.iloc[0]
    # Preserve the original six-model protocol. Stop if a new run differs.
    if winner["Configuration"] != "Tuned" or winner["Model_Key"] != "xgboost" or (
        pca.loc[pca["Representation"].ne("Without PCA"), "Validation_RMSE"].min() < winner["Validation_RMSE"]
    ):
        raise ValueError("Validation ranking differs from the approved selection; review before testing.")
    key = winner["Model_Key"]
    path = run_path(SELECTED_RUNS[key], "Pipeline", "joblib")
    model = joblib.load(path).named_steps["model"]
    protect_output(COMPARISON_DIR)
    table.to_csv(COMPARISON_DIR / "ADR_Final_Baseline_vs_Tuned.csv", index=False)
    table.loc[table["Configuration"].eq("Tuned")].to_csv(COMPARISON_DIR / "ADR_Final_Tuned_Comparison.csv", index=False)
    pd.DataFrame(improvements).to_csv(COMPARISON_DIR / "ADR_Final_Tuning_Improvement.csv", index=False)
    pca.to_csv(COMPARISON_DIR / "ADR_Final_PCA_Comparison.csv", index=False)
    write_json(COMPARISON_DIR / "ADR_Selected_Model_Config.json", {
        "Selected_Model": MODEL_NAMES[key], "Model_Key": key, "Configuration": "Tuned",
        "Selection_Metric": "Validation_RMSE", "Selection_Data": "Validation Set",
        "Feature_Representation": "Without PCA", "PCA_Used": False,
        "Validation_RMSE": winner["Validation_RMSE"], "Validation_R2": winner["Validation_R2"],
        "Validation_MAE": winner["Validation_MAE"], "Pipeline_Path": path.relative_to(ROOT).as_posix(),
        "Hyperparameters": model.get_params(), "Prediction_Clipping_Used": False,
        "Test_Set_Evaluated": False, "Final_Test_Evaluation_Pending": True,
    })
    print(table[["Model", "Configuration", "Validation_MAE", "Validation_RMSE", "Validation_R2"]].to_string(index=False))
    print("Selected before test:", MODEL_NAMES[key], "| Without PCA")


def test_models():
    """Evaluate the six frozen configurations once without retraining."""
    if TEST_DIR.exists() and any(TEST_DIR.iterdir()):
        raise FileExistsError("Existing test results protected. Use --stage summary.")
    selection = json.loads((COMPARISON_DIR / "ADR_Selected_Model_Config.json").read_text(encoding="utf-8"))
    assert selection["Model_Key"] == "xgboost" and selection["Configuration"] == "Tuned"
    assert not selection["PCA_Used"] and not selection["Test_Set_Evaluated"]
    # Check all saved models exist before opening the test partition.
    baseline_models = {name: joblib.load(BASELINE_DIR / f"ADR_{name}_Final_Baseline.joblib") for name in MODEL_NAMES}
    tuned_models = {name: joblib.load(run_path(run, "Pipeline", "joblib")) for name, run in SELECTED_RUNS.items()}
    for name in MODEL_NAMES:
        verify_saved_model(name, baseline_models[name])
        verify_saved_model(name, tuned_models[name], tuned=True)
    verify_processed(("test",))
    X_processed, y_test, ids = read_processed("test")
    df = load_source()
    X_test, y_raw, _ = get_partition(df, load_final_split(df), "test")
    assert len(X_test) == 11972 and np.array_equal(ids, X_test.index.to_numpy())
    assert np.allclose(y_raw, y_test, rtol=0, atol=1e-9)
    rows = []
    predictions = pd.DataFrame({INDEX_COLUMN: ids, "Actual_ADR": y_test})
    for name in MODEL_NAMES:
        for config, model, X, reference in (
            ("Baseline", baseline_models[name], X_processed, baseline_record(name)),
            ("Tuned", tuned_models[name], X_test, tuned_record(SELECTED_RUNS[name])),
        ):
            pred = model.predict(X)  # No refit, new parameters or clipping.
            selected = name == selection["Model_Key"] and config == selection["Configuration"]
            row = {"Model": MODEL_NAMES[name], "Model_Key": name, "Configuration": config,
                   "Selected_Before_Test": selected, "Validation_RMSE": reference["Validation_RMSE"],
                   "Validation_R2": reference["Validation_R2"],
                   **calculate_metrics(y_test, pred, "Test")}
            row["Validation_Test_RMSE_Gap"] = row["Test_RMSE"] - row["Validation_RMSE"]
            rows.append(row)
            predictions[f"{name}_{config}_Prediction"] = pred
            predictions[f"{name}_{config}_Absolute_Error"] = np.abs(y_test - pred)
    protect_output(TEST_DIR)
    table = pd.DataFrame(rows)
    table.to_csv(TEST_DIR / "ADR_Final_Test_Results.csv", index=False)
    predictions.to_csv(TEST_DIR / "ADR_Final_Test_Predictions.csv", index=False)
    table.loc[table["Selected_Before_Test"]].to_csv(TEST_DIR / "ADR_Selected_Model_Test_Results.csv", index=False)
    changes = []
    for name in MODEL_NAMES:
        base = table.loc[table["Model_Key"].eq(name) & table["Configuration"].eq("Baseline")].iloc[0]
        tuned = table.loc[table["Model_Key"].eq(name) & table["Configuration"].eq("Tuned")].iloc[0]
        changes.append({"Model": MODEL_NAMES[name],
                        "Baseline_Test_RMSE": base["Test_RMSE"], "Tuned_Test_RMSE": tuned["Test_RMSE"],
                        "RMSE_Improvement_Percent": 100 * (1 - tuned["Test_RMSE"] / base["Test_RMSE"]),
                        "MAE_Improvement_Percent": 100 * (1 - tuned["Test_MAE"] / base["Test_MAE"]),
                        "R2_Change": tuned["Test_R2"] - base["Test_R2"]})
    pd.DataFrame(changes).to_csv(TEST_DIR / "ADR_Test_Baseline_vs_Tuned.csv", index=False)
    write_json(TEST_DIR / "ADR_Final_Test_Evaluation_Record.json", {
        "Selected_Model": selection["Selected_Model"], "Test_Set_Evaluated": True,
        "Final_Test_Evaluation_Pending": False, "Test_Rows": len(ids),
        "Configurations_Evaluated": len(table), "Model_Retraining": False,
        "Prediction_Clipping": False, "Model_Selection_Changed": False,
    })
    print(table[["Model", "Configuration", "Test_MAE", "Test_RMSE", "Test_R2"]].to_string(index=False))


def tolerance_analysis():
    """Optional acceptance rates, NOT classification accuracy."""
    df = pd.read_csv(TEST_DIR / "ADR_Final_Test_Predictions.csv")
    actual = df["Actual_ADR"].to_numpy(dtype=float)
    assert len(actual) == 11972 and df[INDEX_COLUMN].is_unique
    assert np.isfinite(actual).all() and (actual >= 0).all()
    protect_output(TOLERANCE_DIR)
    absolute, relative, zeros = [], [], []
    for name in MODEL_NAMES:
        for config in ("Baseline", "Tuned"):
            errors = np.abs(actual - df[f"{name}_{config}_Prediction"].to_numpy(dtype=float))
            assert np.isfinite(errors).all()
            # Relative errors are undefined when actual ADR is zero.
            positive = actual > 0
            relative_errors = 100 * errors[positive] / actual[positive]
            for collection, values, tolerances, label in (
                (absolute, errors, [5, 10, 15, 20, 30], "Absolute_Tolerance"),
                (relative, relative_errors, [5, 10, 20], "Relative_Tolerance_Percentage"),
                (zeros, errors[~positive], [5, 10, 15, 20, 30], "Absolute_Tolerance"),
            ):
                if not len(values):
                    continue
                for threshold in tolerances:
                    accepted = int(np.sum(values <= threshold))
                    collection.append({"Model": MODEL_NAMES[name], "Configuration": config, label: threshold,
                                       "Total_Samples": len(values), "Correct_Predictions": accepted,
                                       "Incorrect_Predictions": len(values) - accepted,
                                       "Within_Tolerance_Percentage": 100 * accepted / len(values),
                                       "Outside_Tolerance_Percentage": 100 * (len(values) - accepted) / len(values)})
    for name, rows in (("Absolute", absolute), ("Relative", relative), ("Zero_ADR", zeros)):
        pd.DataFrame(rows).to_csv(TOLERANCE_DIR / f"ADR_{name}_Tolerance_Results.csv", index=False)
    print("Saved tolerance analysis; no models or test predictions were changed.")


def summary():
    """Read existing result tables only (no training or new test evaluation)."""
    for path in (BASELINE_PATH, COMPARISON_DIR / "ADR_Final_Baseline_vs_Tuned.csv",
                 PCA_MODEL_DIR / "ADR_PCA_Model_Results.csv", TEST_DIR / "ADR_Final_Test_Results.csv"):
        if path.exists():
            table = pd.read_csv(path)
            columns = [c for c in ("Model", "Configuration", "Representation", "Validation_MAE",
                                   "Validation_RMSE", "Validation_R2", "Test_MAE", "Test_RMSE", "Test_R2") if c in table]
            print(f"\n{path.name}\n{table[columns].to_string(index=False)}")


# ============================================================
# REPORTING: read existing results; no fit or predict calls.
# ============================================================

def save_report_table(path, table):
    """Write a derived CSV only if it does not already exist."""
    if not path.exists():
        table.to_csv(path, index=False)


def save_report_json(path, value):
    """Keep earlier metadata intact."""
    if not path.exists():
        write_json(path, value)


def save_report_figure(path, fig, plt):
    """Save the current figure and release its memory."""
    try:
        if not path.exists():
            fig.tight_layout()
            fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def report_bar(plt, table, path, title, ylabel, xlabel, fmt="%.4f", percent=False):
    """Shared plotting function for all grouped bar comparisons."""
    if path.exists():
        return
    ax = table.plot(kind="bar", figsize=(12, 6), width=0.75,
                    color=["steelblue", "seagreen", "darkorange"][:len(table.columns)],
                    edgecolor="black")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3, fontsize=9)
    ax.margins(y=0.18)
    if percent:
        ax.set_ylim(0, 120)
    if len(table.columns) == 1:
        ax.get_legend().remove()
    save_report_figure(path, ax.figure, plt)


def tuning_reports():
    """Restore the readable CV tables and saved model configuration reports."""
    params = {}
    for run in ("random_forest_focused", "xgboost_focused", "xgboost_extended"):
        name, tag, _, _, _ = SEARCHES[run]
        folder = TUNING_DIR / run
        cv = pd.read_csv(folder / f"ADR_{tag}_CV_Search_Results.csv")
        # Extract hyperparameters and CV statistics from the completed search.
        names = {"param_model__n_estimators": "Number_of_Trees"}
        if name == "xgboost":
            names.update({"param_model__learning_rate": "Learning_Rate",
                          "param_model__max_depth": "Maximum_Depth"})
        names.update({c: c for c in ("Mean_Train_RMSE", "Mean_CV_RMSE", "CV_RMSE_Std")})
        names.update({"mean_fit_time": "Mean_Fit_Time_Seconds" if name == "xgboost" else "mean_fit_time",
                      "rank_test_score": "Rank" if name == "xgboost" else "rank_test_score"})
        save_report_table(folder / f"ADR_{tag}_CV_Summary.csv",
                          cv.sort_values("rank_test_score")[list(names)].rename(columns=names))
        # Read the fitted estimator only to retrieve its configuration.
        pipeline = joblib.load(run_path(run, "Pipeline", "joblib"))
        model = pipeline.named_steps["model"]
        if name == "xgboost":
            path = folder / "ADR_XGBoost_Internal_Config.json"
            if not path.exists():
                path.write_text(model.get_booster().save_config(), encoding="utf-8")
        if SELECTED_RUNS[name] == run:
            verify_saved_model(name, pipeline, tuned=True)
            params[name] = model.get_params()
        del model, pipeline

    # Add the Decision Tree settings to the approved parameter dictionary.
    tree = joblib.load(run_path(SELECTED_RUNS["decision_tree"], "Pipeline", "joblib"))
    verify_saved_model("decision_tree", tree, tuned=True)
    params["decision_tree"] = tree.named_steps["model"].get_params()
    del tree
    save_report_json(COMPARISON_DIR / "ADR_Final_Tuned_Hyperparameters.json", params)
    save_report_json(PCA_MODEL_DIR / "ADR_PCA_Model_Hyperparameters.json",
                     {name: params[name] for name in ("random_forest", "xgboost")})

    # Compare the three already completed XGBoost configurations.
    base = baseline_record("xgboost")
    previous = tuned_record("xgboost_focused")
    extended = tuned_record("xgboost_extended")
    metrics = ["Train_MAE", "Train_MSE", "Train_RMSE", "Train_R2", "Validation_MAE",
               "Validation_MSE", "Validation_RMSE", "Validation_R2", "Train_Negative_Predictions",
               "Validation_Negative_Predictions", "Validation_Minimum_Prediction", "R2_Gap", "RMSE_Gap"]
    rows = [{"Metric": key, "Baseline": base[key], "Previous_Tuned": previous[key],
             "Extended_Tuned": extended[key], "Change_vs_Previous": extended[key] - previous[key]}
            for key in metrics]
    rows.append({"Metric": "Mean_CV_RMSE", "Baseline": previous["Baseline_CV_RMSE"],
                 "Previous_Tuned": previous["Best_CV_RMSE"], "Extended_Tuned": extended["Best_CV_RMSE"],
                 "Change_vs_Previous": extended["Best_CV_RMSE"] - previous["Best_CV_RMSE"]})
    save_report_table(TUNING_DIR / "xgboost_extended" / "ADR_XGBoost_Three_Stage_Comparison.csv",
                      pd.DataFrame(rows))


def pca_reports(plt):
    """Recreate the explained-variance plots and five PCA comparisons."""
    components = pd.read_csv(PCA_DIR / "ADR_PCA_Component_Variance.csv")
    thresholds = pd.read_csv(PCA_DIR / "ADR_PCA_Threshold_Comparison.csv")
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(components["Principal_Component"], components["Cumulative_Variance_Percent"], color="steelblue")
    for color, row in zip(("darkorange", "seagreen", "purple"), thresholds.to_dict("records")):
        n, threshold = row["Required_Components"], row["Target_Variance_Percent"]
        ax.axhline(threshold, color=color, linestyle="--", alpha=0.6)
        ax.axvline(n, color=color, linestyle=":", alpha=0.6)
        ax.scatter(n, row["Retained_Variance_Percent"], color=color, label=f"{threshold:.0f}%: {n:.0f} components")
    ax.set(title="ADR Regression - Cumulative Explained Variance",
           xlabel="Number of Principal Components", ylabel="Cumulative explained variance (%)", ylim=(0, 102))
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    save_report_figure(PCA_DIR / "ADR_PCA_Cumulative_Variance.png", fig, plt)

    first = components.head(30)  # Limit the scree plot for readability.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(first["Principal_Component"], first["Explained_Variance_Ratio"] * 100, color="steelblue", edgecolor="black")
    ax.set(title="ADR Regression - PCA Scree Plot", xlabel="Principal Component", ylabel="Explained variance (%)")
    ax.set_xticks(first["Principal_Component"])
    ax.tick_params(axis="x", rotation=45)
    save_report_figure(PCA_DIR / "ADR_PCA_Scree_Plot.png", fig, plt)

    table = pd.read_csv(PCA_MODEL_DIR / "ADR_PCA_Model_Results.csv")
    for metric in ("Validation_MAE", "Validation_RMSE", "Validation_R2", "Input_Dimensions", "Training_Time_Seconds"):
        pivot = table.pivot(index="Model", columns="Representation", values=metric)
        pivot = pivot.reindex(columns=["Without PCA", "PCA 28", "PCA 80"], index=["random_forest", "xgboost"])
        report_bar(plt, pivot, PCA_MODEL_DIR / f"ADR_PCA_{metric}_Comparison.png",
                   f"ADR Regression - PCA {metric.replace('_', ' ')}", metric.replace("_", " "), "Model",
                   fmt="%.0f" if metric == "Input_Dimensions" else "%.4f")


def comparison_reports(plt):
    """Recreate six validation comparison charts and the generalization CSV."""
    table = pd.read_csv(COMPARISON_DIR / "ADR_Final_Baseline_vs_Tuned.csv")
    order = list(MODEL_NAMES.values())
    columns = ["Model", "Configuration", "Train_RMSE", "Validation_RMSE", "RMSE_Gap",
               "Train_R2", "Validation_R2", "R2_Gap"]
    save_report_table(COMPARISON_DIR / "ADR_Final_Generalization_Analysis.csv", table[columns])
    for metric in ("Validation_MAE", "Validation_MSE", "Validation_RMSE", "Validation_R2"):
        pivot = table.pivot(index="Model", columns="Configuration", values=metric).reindex(
            index=order, columns=["Baseline", "Tuned"])
        report_bar(plt, pivot, COMPARISON_DIR / f"ADR_Final_{metric}.png",
                   f"ADR Baseline vs Tuned - {metric.replace('_', ' ')}", metric.replace("_", " "), "Model")
    tuned = table.loc[table["Configuration"].eq("Tuned")].set_index("Model").reindex(order)
    report_bar(plt, tuned[["Train_R2", "Validation_R2"]], COMPARISON_DIR / "ADR_Final_Generalization.png",
               "ADR Tuned Model Generalization", "R2 score", "Model")
    improvement = pd.read_csv(COMPARISON_DIR / "ADR_Final_Tuning_Improvement.csv").set_index("Model").reindex(order)
    report_bar(plt, improvement[["RMSE_Improvement_Percent"]], COMPARISON_DIR / "ADR_Final_RMSE_Improvement.png",
               "Validation RMSE Improvement After Tuning", "RMSE improvement (%)", "Model", fmt="%.2f%%")


def test_reports(plt):
    """Plot saved test results and calculate error statistics from saved predictions."""
    table = pd.read_csv(TEST_DIR / "ADR_Final_Test_Results.csv")
    predictions = pd.read_csv(TEST_DIR / "ADR_Final_Test_Predictions.csv")
    actual = predictions["Actual_ADR"].to_numpy(dtype=float)
    assert len(actual) == 11972 and predictions[INDEX_COLUMN].is_unique
    assert np.isfinite(actual).all() and (actual >= 0).all()
    assert len(table) == 6 and table["Selected_Before_Test"].sum() == 1
    selected = table.loc[table["Selected_Before_Test"]].iloc[0]
    assert selected["Model"] == "XGBoost" and selected["Configuration"] == "Tuned"
    order = list(MODEL_NAMES.values())
    detailed = []
    for key, name in MODEL_NAMES.items():
        for config in ("Baseline", "Tuned"):
            pred = predictions[f"{key}_{config}_Prediction"].to_numpy(dtype=float)
            errors = np.abs(actual - pred)  # Absolute error, not a new prediction.
            stored = table.loc[table["Model"].eq(name) & table["Configuration"].eq(config)]
            assert len(stored) == 1
            # Ensure the stored predictions agree with the reported test metrics.
            for metric, value in calculate_metrics(actual, pred, "Test").items():
                if metric in stored.columns:
                    assert np.isclose(value, stored[metric].item(), atol=1e-6, rtol=1e-6), f"{name} {config}: {metric} differs."
            detailed.append({"Model": name, "Configuration": config, "Test_Samples": len(actual),
                             "Positive_ADR_Samples": int((actual > 0).sum()), "Zero_ADR_Samples": int((actual == 0).sum()),
                             "Exact_Matches": int((errors == 0).sum()), "Matches_Within_0_01": int((errors <= 0.01).sum()),
                             "Median_Absolute_Error": np.median(errors), "Mean_Absolute_Error": errors.mean(),
                             "P90_Absolute_Error": np.percentile(errors, 90), "P95_Absolute_Error": np.percentile(errors, 95),
                             "Maximum_Absolute_Error": errors.max(), "Negative_Predictions": int((pred < 0).sum())})
    save_report_table(TOLERANCE_DIR / "ADR_Test_Error_Statistics.csv", pd.DataFrame(detailed))

    for metric in ("Test_MAE", "Test_MSE", "Test_RMSE", "Test_R2"):
        pivot = table.pivot(index="Model", columns="Configuration", values=metric).reindex(
            index=order, columns=["Baseline", "Tuned"])
        report_bar(plt, pivot, TEST_DIR / f"ADR_Final_{metric}.png",
                   f"ADR Final - {metric.replace('_', ' ')}", metric.replace("_", " "), "Model")
    labels = table["Model"] + "\n" + table["Configuration"]
    pivot = table[["Validation_RMSE", "Test_RMSE"]].set_axis(labels)
    report_bar(plt, pivot, TEST_DIR / "ADR_Validation_vs_Test_RMSE.png",
               "ADR Validation vs Test RMSE", "RMSE", "Model configuration", fmt="%.2f")

    pred = predictions["xgboost_Tuned_Prediction"].to_numpy(dtype=float)
    residuals = actual - pred  # Positive residual means the model underpredicted.
    limits = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(actual, pred, alpha=0.25, s=12, color="steelblue")
    ax.plot(limits, limits, "r--", label="Perfect prediction")
    ax.set(title="Tuned XGBoost - Actual vs Predicted Test ADR", xlabel="Actual ADR", ylabel="Predicted ADR")
    ax.legend()
    ax.grid(alpha=0.25)
    save_report_figure(TEST_DIR / "ADR_XGBoost_Actual_vs_Predicted.png", fig, plt)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(pred, residuals, alpha=0.25, s=12, color="steelblue")
    ax.axhline(0, color="red", linestyle="--")
    ax.set(title="Tuned XGBoost - Test Residual Analysis", xlabel="Predicted ADR", ylabel="Residual (Actual - Predicted)")
    ax.grid(alpha=0.25)
    save_report_figure(TEST_DIR / "ADR_XGBoost_Test_Residuals.png", fig, plt)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(residuals, bins=60, color="steelblue", edgecolor="black")
    ax.axvline(0, color="red", linestyle="--")
    ax.set(title="Tuned XGBoost - Test Residual Distribution", xlabel="Residual (Actual - Predicted)", ylabel="Frequency")
    save_report_figure(TEST_DIR / "ADR_XGBoost_Residual_Distribution.png", fig, plt)


def tolerance_reports(plt):
    """Restore four charts of acceptance within explicitly defined tolerances."""
    for kind, column, label in (("Absolute", "Absolute_Tolerance", "Absolute error tolerance (ADR units)"),
                                ("Relative", "Relative_Tolerance_Percentage", "Relative error tolerance (%)")):
        table = pd.read_csv(TOLERANCE_DIR / f"ADR_{kind}_Tolerance_Results.csv")
        assert (table["Correct_Predictions"] + table["Incorrect_Predictions"] == table["Total_Samples"]).all()
        for config in ("Baseline", "Tuned"):
            pivot = table.loc[table["Configuration"].eq(config)].pivot(
                index=column, columns="Model", values="Within_Tolerance_Percentage")
            report_bar(plt, pivot.reindex(columns=list(MODEL_NAMES.values())),
                       TOLERANCE_DIR / f"ADR_{config}_{kind}_Tolerance.png",
                       f"{config} Models - Tolerance-Based Evaluation", "Predictions within tolerance (%)",
                       label, fmt="%.1f%%", percent=True)


def reports():
    """Restore the missing 25 charts and 11 reports without retraining."""
    from adr_preprocessing import save_validation_report
    import matplotlib
    matplotlib.use("Agg")  # Save images without opening any GUI window.
    import matplotlib.pyplot as plt

    # An explicit post-test stage: don't use these results for model selection.
    required = [BASELINE_PATH, PCA_DIR / "ADR_PCA_Component_Variance.csv",
                PCA_DIR / "ADR_PCA_Threshold_Comparison.csv", PCA_MODEL_DIR / "ADR_PCA_Model_Results.csv",
                COMPARISON_DIR / "ADR_Final_Baseline_vs_Tuned.csv",
                COMPARISON_DIR / "ADR_Final_Tuning_Improvement.csv",
                TEST_DIR / "ADR_Final_Test_Results.csv", TEST_DIR / "ADR_Final_Test_Predictions.csv",
                TOLERANCE_DIR / "ADR_Absolute_Tolerance_Results.csv",
                TOLERANCE_DIR / "ADR_Relative_Tolerance_Results.csv"]
    for run in SELECTED_RUNS.values():
        required.extend([run_path(run, "Pipeline", "joblib"), run_path(run, "Results", "csv")])
    for run in ("random_forest_focused", "xgboost_focused", "xgboost_extended"):
        required.append(run_path(run, "CV_Search_Results", "csv"))
    required.extend([run_path("xgboost_focused", "Pipeline", "joblib"), run_path("xgboost_focused", "Results", "csv")])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Complete the earlier stages first. Missing:\n" + "\n".join(missing))

    before = set(FINAL_DIR.rglob("*"))  # Count genuinely new report files.
    save_validation_report()
    tuning_reports()
    pca_reports(plt)
    comparison_reports(plt)
    test_reports(plt)
    tolerance_reports(plt)
    new = sorted(path for path in FINAL_DIR.rglob("*") if path.is_file() and path not in before)
    for path in new:
        print("Created:", path.relative_to(FINAL_DIR))
    print(f"REPORTS COMPLETED: {len(new)} new files. Existing artifacts preserved.")
    print("No models retrained, no new predictions generated, no model selection changed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["tune", "pca-analysis", "pca", "compare", "test", "tolerance", "summary", "reports"],
                        default="tune")
    parser.add_argument("--model", choices=[*SEARCHES, "all"],
                        help="Choose a search; 'all' runs all five in their original order.")
    args = parser.parse_args()
    if args.stage == "tune":
        if not args.model:
            parser.error("--model is required for tuning.")
        # The broad random forest search is retained for complete reproducibility.
        for run in (SEARCHES if args.model == "all" else [args.model]):
            tune(run)
    else:
        if args.model:
            parser.error("--model is only used for tuning.")
        {"pca-analysis": pca_analysis, "pca": pca_models, "compare": compare_models,
         "test": test_models, "tolerance": tolerance_analysis, "summary": summary, "reports": reports}[args.stage]()


if __name__ == "__main__":
    main()