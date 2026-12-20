# Search space (built from the data, not guessed):
#   min_samples : MIN_SAMPLES + the baseline value (2 x features)
#   eps         : for each min_samples, the knee and the 50/70/80/90/95th
#                 percentiles of its own k-distance curve
#
# Optimization metric (unsupervised, no labels used):
#   1. Eligible: 2-10 clusters, noise <= 20%, every cluster >= 2% of bookings (same as K-Means/GMM)
#   2. Rank by validation Silhouette_Noise_As_Cluster (higher is better)
#   3. Ties: lower validation DBI, then lower validation noise

# Standard Python library
import sys

# Data analysis libraries
import numpy as np
import pandas as pd

# Shared DBSCAN functions from the baseline
from src.clustering.baseline.model_c import (
    load_preprocessing, train_dbscan, predict_dbscan, evaluate,
    baseline_params, k_distances, find_knee, plot_k_distance,
    save_distribution, save_profiles, plot_pca, save_artifacts
)


MIN_SAMPLES = [10, 20, 50, 100, 150, 200, 250]
# Test different eps radii from the k-distance percentiles
EPS_PERCENTILES = [50, 70, 80, 90, 95]

# Search version identifier to prevent mixing outdated tuning results with the current experiment.
SEARCH_VERSION = "v5"

RANKING = ["Validation_Silhouette_Noise_As_Cluster",
           "Validation_DBI",
           "Validation_Noise_pct"]


# ============================================================
# 1. SEARCH GRID FROM THE K-DISTANCE PLOTS
# ============================================================

def build_grid(X_train, OUT):
    """Generate data-driven DBSCAN hyperparameter candidates."""

    # Include the baseline density requirement.
    baseline_m = 2 * X_train.shape[1]
    grid = []

    # Calculate a separate k-distance curve for each min_samples.
    for m in sorted(set(MIN_SAMPLES + [baseline_m])):
        d = k_distances(X_train, m)
        knee = find_knee(d)

        plot_k_distance(d, m, knee, OUT / f"dbscan_k_distance_k{m}.png")

        # Generate unique epsilon candidates from knee and percentiles.
        eps_values = {round(knee, 4)}
        eps_values.update(round(float(np.percentile(d, p)), 4)
                          for p in EPS_PERCENTILES)

        # Store valid epsilon and min_samples combinations.
        grid += [(eps, m) for eps in sorted(eps_values) if eps > 0]

    return grid


# ============================================================
# 2. ELIGIBILITY AND BEST CONFIGURATION
# ============================================================

# v# Identify eligible configurations with valid cluster counts (2–10),
# low noise (≤20%), meaningful cluster sizes (≥2%), and a valid
# validation Silhouette score before selecting the best model.
def is_eligible(r):
    return bool(
        2 <= r["Training_Clusters"] <= 10
        and 2 <= r["Validation_Clusters"] <= 10
        and r["Training_Noise_pct"] <= 20
        and r["Validation_Noise_pct"] <= 20
        and r["Training_Smallest_Cluster_pct"] >= 2
        and r["Validation_Smallest_Cluster_pct"] >= 2
        and np.isfinite(r["Validation_Silhouette_Noise_As_Cluster"])
    )


# ============================================================
# BEST CONFIGURATION SELECTION
# ============================================================

def pick_best(results):
    """Select the best eligible configuration or a marked fallback."""

    # 1. Validate available tuning results.
    if results.empty or "Validation_Clusters" not in results:
        return None, None

    # 2. Exclude configurations without validation Silhouette scores.
    ranked = results.dropna(subset=["Validation_Silhouette_Noise_As_Cluster"])

    # 3. Prioritize configurations satisfying eligibility constraints.
    pool = ranked[ranked["Eligible"].astype(bool)]
    rule = "Eligible"

    # 4. Use a fallback when no configuration meets all constraints.
    # I relax the noise, minimum cluster size and training cluster count constraints while retaining the requirement of 2–10 validation clusters. 
    # The selected configuration is clearly marked as not eligible.
    if pool.empty:
        print("No eligible configuration. Falling back to the best one with "
              "2-10 validation clusters (it breaks the noise/size rules).")
        pool = ranked[ranked["Validation_Clusters"].between(2, 10)]
        rule = "Fallback - not eligible"

    # Stop if no selectable configuration exists.
    if pool.empty:
        return None, None

    # 5. Rank candidates using the configured metric priorities.
    best = pool.sort_values(RANKING, ascending=[False, True, True]).iloc[0]

    return best, rule


# ============================================================
# LOAD PREVIOUS TUNING RESULTS
# ============================================================

def load_previous(path, n_features):
    """Load compatible saved tuning results."""

    # 1. Return an empty list if no previous results exist.
    if not path.exists():
        return []

    old = pd.read_csv(path)

    # 2. Check metadata required for search compatibility.
    if "Search_Version" not in old or "Number_of_Features" not in old:
        print("Ignoring old tuning file from an earlier version.")
        return []
#I verify that previous tuning results contain the required search metadata before checking their compatibility with the current experiment


    # 3. Keep results matching the current search version and feature count.
    keep = (old["Search_Version"] == SEARCH_VERSION) & \
           (old["Number_of_Features"] == n_features)

    # Report discarded results.
    if (~keep).any():
        print(f"Ignoring {(~keep).sum()} rows from an older search.")

    # 4. Return compatible results as a list of dictionaries.
    return old[keep].to_dict("records")


# ============================================================
# 3. HYPERPARAMETER TUNING (VALIDATION SET ONLY)
# ============================================================

def tune():

# 1. Load the shared preprocessing for consistent model comparison.
    P = load_preprocessing()
    X_train, X_val, OUT = P["X_train"], P["X_val"], P["OUT"]
    OUT.mkdir(parents=True, exist_ok=True)

# 2. Load compatible previous results to support resuming the search.
    path = OUT / "dbscan_tuning_results.csv"
    results = load_previous(path, X_train.shape[1])

# 3. Generate epsilon and min_samples combinations from training data.
    grid = build_grid(X_train, OUT)

    # Display the total number of candidate configurations.
    print(f"\nSearch grid: {len(grid)} configurations")

    # Test every epsilon and min_samples combination.
    for i, (eps, m) in enumerate(grid, start=1):

        # Skip previously recorded configurations when resuming the search.
        if any(np.isclose(r["Epsilon"], eps) and r["Min_Samples"] == m
               for r in results):
            continue

        # Display search progress and current hyperparameters.
        print(f"\n[{i}/{len(grid)}] eps = {eps}, min_samples = {m}")

        # Train DBSCAN using the current configuration.
        model, seconds = train_dbscan(X_train, eps, m)

        # Record configuration metadata and memory status.
        r = {
            "Search_Version": SEARCH_VERSION,
            "Number_of_Features": X_train.shape[1],
            "Epsilon": eps,
            "Min_Samples": m,
            "Training_Time_Seconds": seconds,
            "Skipped_Memory": model is None,
            "Eligible": False,
        }

        # Evaluate only successfully trained models.
        if model is not None:

            # Calculate basic training statistics to reduce evaluation cost.
            r.update(evaluate(X_train, model.labels_, "Training", scores=False))

            # Predict validation labels and calculate quality metrics.
            r.update(evaluate(X_val, predict_dbscan(model, X_val), "Validation"))

            # Check whether the configuration satisfies project constraints.
            r["Eligible"] = is_eligible(r)

            # Display validation performance and eligibility.
            print(f"clusters = {r['Validation_Clusters']}, "
                  f"noise = {r['Validation_Noise_pct']:.1f}%, "
                  f"silhouette (noise as cluster) = "
                  f"{r['Validation_Silhouette_Noise_As_Cluster']:.4f}, "
                  f"eligible = {r['Eligible']}")

            # Release the model reference before the next configuration.
            del model

              # Save each experiment immediately to support search resumption.
        results.append(r)
        pd.DataFrame(results).to_csv(path, index=False)

    # Convert completed experiments into a DataFrame.
    results = pd.DataFrame(results)

    # Display tuning summary.
    print("\nTotal configurations:", len(results))
    print("Skipped for memory:", int(results["Skipped_Memory"].sum()))
    print("Eligible configurations:", int(results["Eligible"].sum()))

    # Select the best eligible configuration or marked fallback.
    best, rule = pick_best(results)

    # Stop if no usable configuration is available.
    if best is None:
        print("No usable configuration. Widen MIN_SAMPLES / EPS_PERCENTILES.")
        return

    # Display the selected configuration and selection rule.
    print(f"\nBest configuration ({rule}):\n", best.to_string())

    # Display the five highest-ranked eligible configurations.
    if "Validation_Clusters" in results:
        print("\nTop 5 eligible configurations")
        print(results[results["Eligible"].astype(bool)]
              .sort_values(RANKING, ascending=[False, True, True])
              .head()[["Epsilon", "Min_Samples"] + RANKING
                      + ["Validation_Clusters"]]
              .round(4).to_string(index=False))


# ============================================================
# 4. FINAL EVALUATION: BASELINE VS TUNED, TEST SET USED ONCE
# ============================================================

def final():

    # 1. Load shared preprocessing and previous tuning results.
    P = load_preprocessing()
    X_train, X_val, X_test, OUT = P["X_train"], P["X_val"], P["X_test"], P["OUT"]

    path = OUT / "dbscan_tuning_results.csv"
    results = pd.DataFrame(load_previous(path, X_train.shape[1]))

    # 2. Select the best configuration using validation results.
    best, rule = pick_best(results)

    if best is None:
        print("No tuning results for the current search. Run --tune first.")
        return

    # 3. Prepare heuristic baseline and tuned hyperparameters.
    configs = [
        ("Baseline", *baseline_params(X_train, OUT, plot=False), "Heuristic"),
        ("Tuned", float(best["Epsilon"]), int(best["Min_Samples"]), rule),
    ]

    rows = []

    # 4. Train both models using the same training dataset.
    for name, eps, m, selection in configs:

        model, seconds = train_dbscan(X_train, eps, m)

        # Skip configurations exceeding the memory restriction.
        if model is None:
            print(f"{name}: eps too large for memory, skipped.")
            continue

        # 5. Obtain training labels and predict unseen observations.
        labels = {
            "Training": model.labels_,
            "Validation": predict_dbscan(model, X_val),
            "Test": predict_dbscan(model, X_test),
        }

        # Record model parameters and training information.
        r = {
            "Model": "DBSCAN",
            "Version": name,
            "Selection": selection,
            "Epsilon": eps,
            "Min_Samples": m,
            "Metric": "euclidean",
            "Core_Points": len(model.core_sample_indices_),
            "Training_Time_Seconds": seconds,
        }

        # 6. Evaluate training, validation and untouched test data.
        for split, X in [("Training", X_train), ("Validation", X_val),
                         ("Test", X_test)]:
            r.update(evaluate(X, labels[split], split))

        rows.append(r)

        # 7. Visualize test clusters using training-fitted PCA.
        plot_pca(X_train, X_test, labels["Test"], f"DBSCAN {name} - Test",
                 OUT / f"dbscan_{name.lower()}_test_pca.png")

        # 8. Save trained models and fitted preprocessing objects.
        save_artifacts(model, P, f"dbscan_{name.lower()}")

        # 9. Analyze cluster distribution and profiles for the tuned model.
        if name == "Tuned":
            save_distribution(labels["Training"], labels["Validation"],
                              "dbscan_tuned", OUT)

            # Use original feature units with consistent ADR capping.
            data = P["df"].loc[P["train"].index, P["features"]].copy()
            data["ADR"] = data["ADR"].clip(upper=P["cap"])
            save_profiles(data, labels["Training"], P["num"], P["cat"],
                          "dbscan_tuned", OUT)

    # 10. Save the final baseline-versus-tuned comparison.
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "dbscan_comparison.csv", index=False)

    # Display the final evaluation results and comparison guidance.
    print("\nDBSCAN Baseline vs Tuned")
    print(results.round(4).T.to_string())
    print("\nNote: DBSCAN Silhouette/DBI exclude noise points, so they are "
          "inflated compared with K-Means/GMM. Use Silhouette_Noise_As_Cluster "
          "and Noise_pct when comparing algorithms.")

    
# ============================================================
# ENTRY POINT
# ============================================================

def main():

    if "--tune" in sys.argv:
        tune()
    elif "--final" in sys.argv:
        final()
    else:
        print("Usage: python -m src.clustering.tuned.model_c_tuned --tune | --final")


if __name__ == "__main__":
    main()