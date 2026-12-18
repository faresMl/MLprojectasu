# ============================================================
# Gaussian Mixture Model (GMM) - Tuned Model
# ============================================================

# Generate pairs of cluster assignments for stability testing
from itertools import combinations

# Measure model training and search time
from time import perf_counter

# Save trained models and preprocessing objects
import joblib

# Create evaluation graphs
import matplotlib.pyplot as plt

# Perform numerical calculations
import numpy as np

# Organize and export experimental results
import pandas as pd

# Control memory usage during evaluation
from sklearn import config_context

# Import clustering evaluation metrics
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score
)

# Import GMM for random seed stability testing
from sklearn.mixture import GaussianMixture

# Generate hyperparameter combinations
from sklearn.model_selection import ParameterGrid

# Control CPU thread usage during tuning
from threadpoolctl import threadpool_limits

# Reuse the existing GMM training function
from src.clustering.baseline.model_b import train_gmm

# Reuse the shared PCA visualization function
from src.clustering.visualization import plot_clusters


# ============================================================
# 1. Evaluate each GMM configuration
# ============================================================

def evaluate(model, X_train, X_val, minimum):
    """
    Evaluate clustering performance, model fit,
    membership confidence and model eligibility.
    """

    # Assign each validation booking to its most probable component
    labels = model.predict(X_val)

    # Count validation bookings assigned to each component
    counts = np.bincount(
        labels,
        minlength=model.n_components
    )

    # Calculate soft membership probabilities
    probabilities = model.predict_proba(X_val)

    # Check that Silhouette and DBI can be calculated
    valid = 2 <= np.count_nonzero(counts) < len(labels)

    # Return evaluation metrics and eligibility information
    return {

        # Check whether EM reached convergence
        "Converged": model.converged_,

        # Number of EM iterations
        "Iterations": model.n_iter_,

        # Final training lower bound
        "Training_Lower_Bound": model.lower_bound_,

        # Akaike Information Criterion (lower is better)
        "Training_AIC": model.aic(X_train),

        # Bayesian Information Criterion (lower is better)
        "Training_BIC": model.bic(X_train),

        # Average validation log-likelihood (higher is better)
        "Validation_Avg_Log_Likelihood":
            model.score(X_val),

        # Silhouette Score (higher is better)
        "Validation_Silhouette":
            silhouette_score(X_val, labels)
            if valid else np.nan,

        # Davies-Bouldin Index (lower is better)
        "Validation_DBI":
            davies_bouldin_score(X_val, labels)
            if valid else np.nan,

        # Percentage of bookings with at least 99% confidence
        "Validation_High_Confidence_Pct":
            100 * np.mean(
                probabilities.max(axis=1) >= 0.99
            ),

        # Smallest validation cluster
        "Smallest_Validation_Cluster": counts.min(),

        # Minimum acceptable cluster size
        "Minimum_Required": minimum,

        # Accept configurations satisfying all three conditions
        # 1. Valid cluster assignments
        # 2. Successful EM convergence
        # 3. Minimum cluster size of 2%
        "Eligible":
            valid and
            model.converged_ and
            counts.min() >= minimum
    }


# ============================================================
# 2. Define the hyperparameter optimization procedure
# ============================================================

def tune_gmm(X_train, X_val, OUT):
    """
    Perform a two-stage systematic hyperparameter search.

    Stage 1 investigates component counts, covariance types
    and covariance regularization.

    Stage 2 refines the two strongest distinct combinations
    of component count and covariance type.
    """

    # Require at least 2% of validation bookings per cluster
    minimum = int(np.ceil(0.02 * len(X_val)))

    # Create an empty list to store experimental results
    rows = []

    # Define model ranking criteria
    ranking = [
        "Validation_Silhouette",
        "Validation_DBI",
        "N_Init"
    ]


    # ========================================================
    # 3. Stage 1 - Broad hyperparameter investigation
    # ========================================================

    # Define the initial hyperparameter search space
    grid = {

        # Investigate between 2 and 8 Gaussian components
        "k": range(2, 9),

        # Investigate all four covariance structures
        "covariance_type": [
            "diag",
            "spherical",
            "tied",
            "full"
        ],

        # Use one initialization during the initial search
        "n_init": [1],

        # Investigate two regularization strengths
        "reg_covar": [1e-6, 1e-3]
    }

    # Generate all initial hyperparameter combinations
    # 7 component counts x 4 covariance types x 2 regularizations
    # Total = 56 configurations
    candidates = list(ParameterGrid(grid))


    # ========================================================
    # 4. Train and evaluate each configuration
    # ========================================================

    # Perform both stages of the hyperparameter search
    for stage in [1, 2]:

        # Loop through the current stage's configurations
        for i, params in enumerate(candidates, 1):

            # Display search progress
            print(
                f"Stage {stage}, fit {i}/{len(candidates)}",
                params,
                flush=True
            )

            # Reuse our baseline GMM training function
            # Unpack the current hyperparameter dictionary
            model, seconds = train_gmm(
                X_train,
                **params
            )

            # Store the current configuration and its results
            rows.append({

                # Current search stage
                "Stage": stage,

                # Investigated hyperparameters
                "Clusters": params["k"],

                "Covariance_Type":
                    params["covariance_type"],

                "N_Init": params["n_init"],

                "Reg_Covar": params["reg_covar"],

                # Training duration
                "Training_Time_Seconds": seconds,

                # Include all metrics returned by evaluate()
                **evaluate(
                    model,
                    X_train,
                    X_val,
                    minimum
                )
            })


        # ====================================================
        # 5. Rank and save experimental configurations
        # ====================================================

        # Primary criterion: maximize Silhouette Score
        # Secondary criterion: minimize DBI when Silhouette ties
        # Final tie-breaker: prefer fewer initialization attempts
        trials = pd.DataFrame(rows).sort_values(
            ranking,
            ascending=[False, True, True],
            ignore_index=True
        )

        # Save all configurations, including rejected ones
        trials.to_csv(
            OUT / "gmm_tuning_search.csv",
            index=False
        )

        # Retain eligible configurations for model selection
        eligible = trials[trials["Eligible"]]

        # Handle the case where no configuration is eligible
        if eligible.empty:
            raise ValueError(
                "No converged model met the 2% validation size rule."
            )


        # ====================================================
        # 6. Stage 2 - Refine the strongest configurations
        # ====================================================

        if stage == 1:

            # Save the complete regularization investigation
            trials.to_csv(
                OUT / "gmm_regularization_check.csv",
                index=False
            )

            # Create a new list of configurations
            candidates = []

            # Select the two strongest distinct combinations
            # of component count and covariance type
            pairs = eligible.drop_duplicates(
                ["Clusters", "Covariance_Type"]
            ).head(2)

            # Loop through the selected combinations
            for _, row in pairs.iterrows():

                # Investigate three regularization strengths
                for reg in [1e-6, 1e-4, 1e-3]:

                    # Investigate initialization attempts
                    for starts in [1, 3, 5]:

                        # Skip configurations already evaluated
                        # during the first search stage
                        if starts == 1 and reg in [1e-6, 1e-3]:
                            continue

                        # Store the new configuration
                        candidates.append({

                            "k": int(row["Clusters"]),

                            "covariance_type":
                                row["Covariance_Type"],

                            "n_init": starts,

                            "reg_covar": reg
                        })

    # Return all trials and the highest-ranked eligible configuration
    return trials, eligible.iloc[0]


# ============================================================
# 7. Investigate model stability across random seeds
# ============================================================

def check_stability(X_train, X_val, trials, baseline, OUT):
    """
    Investigate sensitivity to random initialization.

    Evaluate the baseline and the two highest-ranked
    eligible configurations with distinct component counts.
    """

    # Select eligible configurations
    eligible = trials[trials["Eligible"]]

    # Select the best configuration for each component count
    # and retain the two highest-ranked component counts
    finalists = eligible.drop_duplicates(
        "Clusters"
    ).head(2)

    # Include the original baseline in the stability experiment
    cases = pd.concat(
        [baseline, finalists]
    ).drop_duplicates()

    # Store detailed results for every random seed
    rows = []

    # Store summarized stability results
    summary = []

    # Loop through the configurations being investigated
    for _, row in cases.iterrows():

        # Retrieve the current configuration
        settings = {

            "Clusters": int(row["Clusters"]),

            "Covariance_Type": row["Covariance_Type"],

            "N_Init": int(row["N_Init"]),

            "Reg_Covar": float(row["Reg_Covar"])
        }

        # Store predicted labels from different random seeds
        labels = []

        # Store evaluation metrics from different random seeds
        runs = []

        # Investigate five random seeds
        for seed in [42, 0, 1, 2, 3]:

            # Keep all hyperparameters fixed except the random seed
            model = GaussianMixture(

                n_components=settings["Clusters"],

                covariance_type=settings["Covariance_Type"],

                n_init=settings["N_Init"],

                reg_covar=settings["Reg_Covar"],

                init_params="kmeans",

                max_iter=100,

                tol=1e-3,

                random_state=seed
            )

            # Train the model on the original training data
            model.fit(X_train)

            # Store validation cluster assignments
            labels.append(
                model.predict(X_val)
            )

            # Evaluate the current model
            scores = evaluate(
                model,
                X_train,
                X_val,
                int(row["Minimum_Required"])
            )

            # Store the configuration, random seed and metrics
            runs.append({

                **settings,

                "Seed": seed,

                **scores
            })


        # ====================================================
        # 8. Calculate Adjusted Rand Index (ARI)
        # ====================================================

        # Compare every possible pair of cluster assignments
        # Five random seeds produce ten unique comparisons
        ari = [
            adjusted_rand_score(a, b)
            for a, b in combinations(labels, 2)
        ]

        # Add the detailed seed results to the complete list
        rows.extend(runs)

        # Convert current seed results into a DataFrame
        runs = pd.DataFrame(runs)

        # Summarize the stability of the current configuration
        summary.append({

            **settings,

            # Number of runs satisfying eligibility conditions
            "Eligible_Runs": runs["Eligible"].sum(),

            # Lowest Silhouette Score across seeds
            "Min_Silhouette":
                runs["Validation_Silhouette"].min(),

            # Highest Silhouette Score across seeds
            "Max_Silhouette":
                runs["Validation_Silhouette"].max(),

            # Average Davies-Bouldin Index across seeds
            "Mean_DBI":
                runs["Validation_DBI"].mean(),

            # Lowest agreement between two different runs
            "Min_ARI": min(ari),

            # Average agreement between all pairs of runs
            "Mean_ARI": np.mean(ari)
        })

    # Save detailed random seed results
    pd.DataFrame(rows).to_csv(
        OUT / "gmm_seed_check.csv",
        index=False
    )

    # Convert the stability summary into a DataFrame
    summary = pd.DataFrame(summary)

    # Save summarized stability results
    summary.to_csv(
        OUT / "gmm_stability.csv",
        index=False
    )

    # Display stability results
    print("\nGMM Stability Analysis")
    print(summary.round(4).to_string(index=False))


# ============================================================
# 9. Visualize evaluation metrics against component count
# ============================================================

def save_plots(trials, best, OUT):
    """
    Plot Silhouette and Davies-Bouldin scores using the
    highest-ranked eligible configuration for each K.
    """

    # Keep eligible configurations only
    eligible = trials[trials["Eligible"]]

    # Retain the highest-ranked configuration for each K
    points = eligible.drop_duplicates("Clusters")

    # Use the number of components as the DataFrame index
    points = points.set_index("Clusters")

    # Include all investigated component counts on the graph
    points = points.reindex(range(2, 9))

    # Retrieve the automatically selected number of components
    k = int(best["Clusters"])

    # Create two graphs beside each other
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4)
    )

    # Define evaluation metrics and graph titles
    metrics = [

        (
            "Validation_Silhouette",
            "Silhouette (higher is better)"
        ),

        (
            "Validation_DBI",
            "Davies-Bouldin (lower is better)"
        )
    ]

    # Create one graph for each evaluation metric
    for ax, (metric, title) in zip(axes, metrics):

        # Plot the metric against the number of components
        ax.plot(
            points.index,
            points[metric],
            "o-",
            color="#176980"
        )

        # Highlight the selected number of components
        ax.axvline(
            k,
            linestyle="--",
            color="#bd4e19"
        )

        # Highlight the selected model's metric value
        ax.scatter(
            k,
            best[metric],
            color="#bd4e19",
            s=80,
            zorder=3
        )

        # Define graph labels and titles
        ax.set(
            title=title,
            xlabel="Components (k)",
            xticks=points.index
        )

        # Add horizontal grid lines
        ax.grid(axis="y", alpha=0.25)

    # Add the selected component count to the figure title
    fig.suptitle(
        f"GMM validation scores - Best eligible trial per k "
        f"- Selected k = {k}"
    )

    # Adjust graph spacing
    fig.tight_layout()

    # Save the evaluation metrics graph
    fig.savefig(
        OUT / "gmm_metrics_by_k.png",
        dpi=180
    )

    # Release the figure from memory
    plt.close(fig)


# ============================================================
# 10. Calculate and save cluster profiles
# ============================================================

def save_profiles(data, labels, num, cat, OUT):
    """
    Describe the discovered training clusters using
    original booking measurement units.
    """

    # Attach predicted cluster assignments
    data["Cluster"] = labels

    # Group training bookings by their assigned cluster
    groups = data.groupby("Cluster")


    # ========================================================
    # 11. Numerical cluster profiling
    # ========================================================

    # Calculate numerical feature means
    means = groups[num].mean()

    # Calculate numerical feature medians
    medians = groups[num].median()

    # Display numerical means
    print("\nCluster Numerical Means")
    print(means.round(2).to_string())

    # Display numerical medians
    print("\nCluster Numerical Medians")
    print(medians.round(2).to_string())

    # Export numerical means
    means.to_csv(
        OUT / "gmm_tuned_means.csv"
    )

    # Export numerical medians
    medians.to_csv(
        OUT / "gmm_tuned_medians.csv"
    )


    # ========================================================
    # 12. Categorical cluster profiling
    # ========================================================

    # Store the most common categories
    modes = []

    # Store complete categorical distributions
    shares = []

    # Loop through each occupied training cluster
    for i, group in groups:

        # Loop through each categorical feature
        for feature in cat:

            # Calculate category frequencies
            counts = group[feature].value_counts(
                dropna=False
            )

            # Store the most common category and its percentage
            modes.append({

                "Cluster": i,

                "Feature": feature,

                "Most_Common_Category": counts.idxmax(),

                "Percentage":
                    100 * counts.max() / len(group)
            })

            # Store all categories and their percentages
            for category, count in counts.items():

                shares.append({

                    "Cluster": i,

                    "Feature": feature,

                    "Category": category,

                    "Count": count,

                    "Percentage":
                        100 * count / len(group)
                })

    # Convert categorical profiles into a DataFrame
    categorical_profile = pd.DataFrame(modes)

    # Display categorical profiles
    print("\nCluster Categorical Profiles")

    print(
        categorical_profile.round(2).to_string(
            index=False
        )
    )

    # Export the most common categories
    categorical_profile.to_csv(
        OUT / "gmm_tuned_categorical.csv",
        index=False
    )

    # Export complete categorical distributions
    pd.DataFrame(shares).to_csv(
        OUT / "gmm_tuned_category_shares.csv",
        index=False
    )


# ============================================================
# 13. Run the complete tuning experiment
# ============================================================

def main():

    # Import shared preprocessing and original booking information
    from src.clustering.preprocessing import (
        X_train, X_val, ROOT, OUT, df, train,
        features, num, cat, cap, scaler, encoder
    )

    # Identify known booking outcome variables
    outcomes = {
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate"
    }

    # Prevent known outcomes from entering clustering
    if outcomes.intersection(features):

        raise ValueError(
            "Remove booking outcomes from clustering features."
        )

    # Control CPU threads and memory usage
    # All validation observations remain included
    with threadpool_limits(limits=1), config_context(
        working_memory=128
    ):

        # Record the search starting time
        start = perf_counter()

        # Perform the complete GMM hyperparameter search
        trials, best = tune_gmm(
            X_train,
            X_val,
            OUT
        )

        # Calculate total hyperparameter search duration
        search_time = perf_counter() - start

        # Display search information
        print("\nHyperparameter Search Summary")

        print("Total configurations:", len(trials))

        print("Eligible configurations:",
              trials["Eligible"].sum())

        print("Rejected configurations:",
              (~trials["Eligible"]).sum())

        print("Minimum required cluster size:",
              best["Minimum_Required"])

        # Display the five highest-ranked eligible configurations
        print("\nTop 5 Eligible GMM Configurations")

        print(
            trials[trials["Eligible"]]
            .head()
            .to_string(index=False)
        )


        # ====================================================
        # 14. Retrieve the original baseline configuration
        # ====================================================

        # Match all four original baseline hyperparameters
        baseline = trials.query(
            "Clusters == 3 and "
            "Covariance_Type == 'diag' and "
            "N_Init == 1 and "
            "Reg_Covar == 1e-6"
        )


        # ====================================================
        # 15. Perform automatic stability investigation
        # ====================================================

        # Investigate sensitivity to initialization
        # Stability testing does not select a favorable seed
        check_stability(
            X_train,
            X_val,
            trials,
            baseline,
            OUT
        )


        # ====================================================
        # 16. Train the selected GMM configuration
        # ====================================================

        # Retrieve the selected number of Gaussian components
        k = int(best["Clusters"])

        # Reuse the existing baseline GMM training function
        # with automatically selected hyperparameters
        model, training_time = train_gmm(

            X_train,

            k=k,

            covariance_type=best["Covariance_Type"],

            n_init=int(best["N_Init"]),

            reg_covar=float(best["Reg_Covar"])
        )

        # Evaluate the final fitted model
        scores = evaluate(
            model,
            X_train,
            X_val,
            int(best["Minimum_Required"])
        )

        # Verify final model convergence and cluster sizes
        if not scores["Eligible"]:

            raise ValueError(
                "The final fit failed the convergence "
                "or size check."
            )


    # ============================================================
    # 17. Save final tuned model results
    # ============================================================

    # Store selected hyperparameters and evaluation results
    results = pd.DataFrame([{

        # Model information
        "Model": "GMM",
        "Version": "Tuned",
        "Training_Samples": len(X_train),
        "Validation_Samples": len(X_val),
        "Number_of_Features": X_train.shape[1],

        # Selected hyperparameters
        "Clusters": k,
        "Covariance_Type": model.covariance_type,
        "Initialization": model.init_params,
        "N_Init": model.n_init,
        "Reg_Covar": model.reg_covar,
        "Max_Iterations": model.max_iter,
        "Tolerance": model.tol,
        "Random_State": model.random_state,
        "Algorithm": "EM",

        # Training and search duration
        "Training_Time_Seconds": training_time,
        "Search_Time_Seconds": search_time,

        # Include every evaluation metric
        **scores
    }])

    # Export final tuned model results
    results.to_csv(
        OUT / "gmm_tuned_results.csv",
        index=False
    )

    # Display final model results
    print("\nGMM Tuned Results")
    print(results.iloc[0].to_string())

    # Display learned parameter dimensions
    print("Means shape:", model.means_.shape)
    print("Covariances shape:", model.covariances_.shape)

    # Display learned mixing weights
    print("Mixing weights:", model.weights_)


    # ============================================================
    # 18. Compare baseline and tuned configurations
    # ============================================================

    # Retrieve the baseline and selected tuned configurations
    comparison = trials.loc[
        [baseline.index[0], best.name]
    ].copy()

    # Identify each model version
    comparison.insert(
        0,
        "Version",
        ["Baseline", "Tuned"]
    )

    # Display baseline-versus-tuned comparison
    print("\nGMM Baseline vs Tuned")
    print(comparison.round(6).to_string(index=False))

    # Export comparison results
    comparison.to_csv(
        OUT / "gmm_comparison.csv",
        index=False
    )

    # Generate Silhouette and Davies-Bouldin graphs
    save_plots(
        trials,
        best,
        OUT
    )


    # ============================================================
    # 19. Obtain final cluster assignments
    # ============================================================

    # Assign training bookings to their most probable component
    train_labels = model.predict(X_train)

    # Assign validation bookings to their most probable component
    val_labels = model.predict(X_val)

    # Calculate validation membership probabilities
    val_probabilities = model.predict_proba(X_val)

    # Display the first five membership probabilities
    print("\nFirst 5 Validation Membership Probabilities")
    print(val_probabilities[:5].round(4))

    # Display the corresponding hard assignments
    print("\nFirst 5 Validation Cluster Labels")
    print(val_labels[:5])


    # ============================================================
    # 20. Calculate cluster distributions
    # ============================================================

    # Count training bookings in each component
    train_counts = np.bincount(
        train_labels,
        minlength=k
    )

    # Count validation bookings in each component
    val_counts = np.bincount(
        val_labels,
        minlength=k
    )

    # Calculate training cluster percentages
    train_percentages = (
        100 * train_counts / len(X_train)
    )

    # Calculate validation cluster percentages
    val_percentages = (
        100 * val_counts / len(X_val)
    )

    # Convert mixing weights into percentages
    mixing_percentages = 100 * model.weights_

    # Store hard assignments and soft mixing weights
    distribution = pd.DataFrame({

        "Cluster": range(k),

        "Training_Count": train_counts,

        "Training_Percentage": train_percentages,

        "Validation_Count": val_counts,

        "Validation_Percentage": val_percentages,

        "Mixing_Weight": model.weights_,

        "Mixing_Percentage": mixing_percentages
    })

    # Display cluster distributions
    print("\nCluster Distribution")
    print(distribution.round(4).to_string(index=False))

    # Export cluster distributions
    distribution.to_csv(
        OUT / "gmm_tuned_distribution.csv",
        index=False
    )


    # ============================================================
    # 21. Prepare original data for cluster interpretation
    # ============================================================

    # Retrieve training bookings in their original units
    profile_data = df.loc[
        train.index,
        features
    ].copy()

    # Apply the same ADR treatment used during preprocessing
    profile_data["ADR"] = profile_data["ADR"].clip(
        upper=cap
    )

    # Calculate and export numerical and categorical profiles
    save_profiles(
        profile_data,
        train_labels,
        num,
        cat,
        OUT
    )


    # ============================================================
    # 22. Visualize tuned GMM clusters using PCA
    # ============================================================

    # PCA is used only for visualization
    # Training and evaluation use all transformed features
    plot_clusters(
        X_train,
        X_val,
        val_labels,
        "GMM Tuned - Validation Bookings",
        OUT / "gmm_tuned_pca.png"
    )


    # ============================================================
    # 23. Save the trained model and preprocessing artifacts
    # ============================================================

    # Define the directory for trained models
    artifacts = ROOT / "artifacts"

    # Create the directory if it does not exist
    artifacts.mkdir(exist_ok=True)

    # Save the tuned model and fitted preprocessing objects
    joblib.dump({

        "model": model,

        "scaler": scaler,

        "encoder": encoder,

        "num": num,

        "cat": cat,

        "adr_cap": cap

    }, artifacts / "gmm_tuned.joblib")

    # Confirm successful completion
    print("\nGMM tuning completed successfully.")


# ============================================================
# Run the tuning experiment only when executed directly
# ============================================================

if __name__ == "__main__":
    main()