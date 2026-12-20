"""ADR regression - evaluation of every saved model (baseline vs tuned).

Loads the six frozen pipelines from artifacts/regression (no retraining, no
new hyperparameters) and reports the required regression metrics

    MAE, MSE, RMSE, R2   on the VALIDATION split (model selection)
                         and the TEST split      (final, reporting only)

Model selection rule: lowest VALIDATION RMSE.  The test split is used only
to report the already-selected configurations; it never changes a choice.
The team's own one-time test evaluation is in
src/regression/outputs/ADR_Final/Test_Evaluation; this module checks that the
saved pipelines reproduce those numbers (column Matches_Team_Test).

Outputs (outputs/regression/):
    ADR_Evaluation_Summary.csv          all metrics, 3 models x 2 configurations
    ADR_Baseline_vs_Tuned.csv           improvement from tuning per model
    ADR_Selected_Model.json             deployed model + selection criterion
    ADR_Validation_Metrics.png          MAE / RMSE / R2 bars (baseline vs tuned)
    ADR_Selected_Actual_vs_Predicted.png
    ADR_Selected_Residuals.png

Run:  python -m src.regression.evaluation
"""

import json

import matplotlib

matplotlib.use("Agg")  # write figures without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.regression import PROJECT_ROOT  # noqa: E402
from src.regression.baseline.models import MODEL_LETTERS, artifact_path  # noqa: E402
from src.regression.preprocessing import FINAL_DIR, load_partitions  # noqa: E402
from train_adr_baselines import MODEL_NAMES, calculate_metrics  # noqa: E402  team code

OUT_DIR = PROJECT_ROOT / "outputs" / "regression"
TEAM_TEST = FINAL_DIR / "Test_Evaluation" / "ADR_Final_Test_Results.csv"
CONFIGS = ("Baseline", "Tuned")
METRICS = ("MAE", "MSE", "RMSE", "R2")


def evaluate_all():
    """Score every saved pipeline on validation and test; return one table."""
    import joblib

    data = load_partitions(("validation", "test"))
    rows, predictions = [], {}
    for name in MODEL_NAMES:
        for config in CONFIGS:
            path = artifact_path(name, config)
            if not path.exists():
                print(f"missing {path.name} - run the baseline/tuned models first")
                continue
            pipe = joblib.load(path)
            row = {"Model": MODEL_NAMES[name], "Model_Key": name, "Letter": MODEL_LETTERS[name],
                   "Configuration": config}
            for split in ("validation", "test"):
                X, y = data[split]
                pred = pipe.predict(X)
                metrics = calculate_metrics(y, pred, split.capitalize())
                row.update({k: v for k, v in metrics.items() if k.split("_", 1)[1] in METRICS})
                predictions[(name, config, split)] = (y, pred)
            row["Validation_Test_RMSE_Gap"] = row["Test_RMSE"] - row["Validation_RMSE"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table["Rank_by_Validation_RMSE"] = table["Validation_RMSE"].rank(method="min").astype(int)
    return table.sort_values("Rank_by_Validation_RMSE"), predictions


def compare_with_team(table):
    """Check our test numbers against the team's saved one-time test results."""
    if not TEAM_TEST.exists():
        table["Matches_Team_Test"] = np.nan
        return table
    team = pd.read_csv(TEAM_TEST)[["Model_Key", "Configuration", "Test_RMSE"]]
    merged = table.merge(team, on=["Model_Key", "Configuration"], how="left", suffixes=("", "_Team"))
    merged["Matches_Team_Test"] = np.isclose(merged["Test_RMSE"], merged["Test_RMSE_Team"], atol=0.05)
    return merged.drop(columns="Test_RMSE_Team")


def baseline_vs_tuned(table):
    rows = []
    for name in MODEL_NAMES:
        part = table[table["Model_Key"].eq(name)].set_index("Configuration")
        if not set(CONFIGS) <= set(part.index):
            continue
        b, t = part.loc["Baseline"], part.loc["Tuned"]
        rows.append({
            "Model": MODEL_NAMES[name],
            "Baseline_Validation_RMSE": b["Validation_RMSE"], "Tuned_Validation_RMSE": t["Validation_RMSE"],
            "Validation_RMSE_Improvement_%": 100 * (1 - t["Validation_RMSE"] / b["Validation_RMSE"]),
            "Baseline_Test_RMSE": b["Test_RMSE"], "Tuned_Test_RMSE": t["Test_RMSE"],
            "Test_RMSE_Improvement_%": 100 * (1 - t["Test_RMSE"] / b["Test_RMSE"]),
            "Validation_R2_Change": t["Validation_R2"] - b["Validation_R2"],
        })
    return pd.DataFrame(rows)


def plot_metrics(table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, metric in zip(axes, ("MAE", "RMSE", "R2")):
        pivot = table.pivot(index="Model", columns="Configuration", values=f"Validation_{metric}")
        pivot.plot.bar(ax=ax, color=["#9db5e8", "#3a6fd8"], rot=0)
        ax.set_title(f"Validation {metric}")
        ax.set_xlabel("")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f" if metric == "R2" else "%.2f", fontsize=8)
    fig.suptitle("ADR regression - baseline vs tuned (validation split)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ADR_Validation_Metrics.png", dpi=150)
    plt.close(fig)


def plot_selected(y, pred, label):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, pred, s=5, alpha=0.3, color="#3a6fd8")
    lim = [0, max(y.max(), pred.max()) * 1.02]
    ax.plot(lim, lim, "r--", lw=1, label="perfect prediction")
    ax.set(xlim=lim, ylim=lim, xlabel="Actual ADR", ylabel="Predicted ADR",
           title=f"{label} - test split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ADR_Selected_Actual_vs_Predicted.png", dpi=150)
    plt.close(fig)

    residuals = y - pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].scatter(pred, residuals, s=5, alpha=0.3, color="#3a6fd8")
    axes[0].axhline(0, color="r", lw=1)
    axes[0].set(xlabel="Predicted ADR", ylabel="Residual (actual - predicted)", title="Residuals vs prediction")
    axes[1].hist(residuals, bins=80, color="#3a6fd8")
    axes[1].set(xlabel="Residual", ylabel="Bookings", title="Residual distribution")
    fig.suptitle(f"{label} - test split")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ADR_Selected_Residuals.png", dpi=150)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table, predictions = evaluate_all()
    if table.empty:
        raise SystemExit("No saved ADR pipelines found.")
    table = compare_with_team(table)
    table.to_csv(OUT_DIR / "ADR_Evaluation_Summary.csv", index=False)
    baseline_vs_tuned(table).to_csv(OUT_DIR / "ADR_Baseline_vs_Tuned.csv", index=False)

    best = table.sort_values("Validation_RMSE").iloc[0]
    selected = {
        "Selected_Model": best["Model"], "Model_Key": best["Model_Key"],
        "Configuration": best["Configuration"],
        "Selection_Criterion": "lowest validation RMSE",
        "Artifact": f"artifacts/regression/{artifact_path(best['Model_Key'], best['Configuration']).name}",
        **{f"Validation_{m}": float(best[f"Validation_{m}"]) for m in METRICS},
        **{f"Test_{m}": float(best[f"Test_{m}"]) for m in METRICS},
    }
    (OUT_DIR / "ADR_Selected_Model.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    plot_metrics(table)
    y, pred = predictions[(best["Model_Key"], best["Configuration"], "test")]
    plot_selected(y, pred, f"{best['Model']} ({best['Configuration']})")

    cols = ["Letter", "Model", "Configuration", "Validation_MAE", "Validation_RMSE", "Validation_R2",
            "Test_MAE", "Test_RMSE", "Test_R2", "Matches_Team_Test"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSelected (lowest validation RMSE): {best['Model']} {best['Configuration']}")
    print(f"Saved in {OUT_DIR}")


if __name__ == "__main__":
    main()