# ============================================================
# K-Means Clustering - Tuned Model
# ============================================================

# Measure training and hyperparameter search time
from time import perf_counter

# Save the trained model and preprocessing objects
import joblib

# Create evaluation graphs
import matplotlib.pyplot as plt

# Perform numerical calculations
import numpy as np

# Organize and export experimental results
import pandas as pd

# Control memory usage during metric calculations
from sklearn import config_context

# Import the K-Means clustering algorithm
from sklearn.cluster import KMeans

# Import clustering evaluation metrics
from sklearn.metrics import (
    davies_bouldin_score,
    silhouette_score
)

# Import hyperparameter optimization tools
from sklearn.model_selection import (
    GridSearchCV,
    PredefinedSplit
)

# Control CPU thread usage during tuning
from threadpoolctl import threadpool_limits

# Reuse the existing K-Means training function
from src.clustering.baseline.model_a import train_kmeans

# Reuse the shared PCA visualization function
from src.clustering.visualization import plot_clusters


# ============================================================
# 1. Evaluate each K-Means configuration
# ============================================================

def evaluate(model, X_val, y=None):
    """
    Evaluate a fitted K-Means model on validation data.

    GridSearchCV calls this function for each configuration.
    The y argument is unused because clustering is unsupervised.
    """

    # Assign validation bookings to the nearest learned centroid
    labels = model.predict(X_val)

    # Count the number of distinct validation clusters
    n_groups = len(np.unique(labels))

    # Check that Silhouette and DBI can be calculated
    if not 2 <= n_groups < len(labels):
        raise ValueError(
            "Silhouette and DBI require at least two groups."
        )

    # Return evaluation metrics for the current configuration
    return {

        # Measure cluster cohesion and separation
        # Higher values are better
        "Silhouette": silhouette_score(X_val, labels),

        # Measure within-cluster scatter relative to separation
        # Lower values are better
        "DBI": davies_bouldin_score(X_val, labels),

        # Retrieve training inertia
        "Inertia": model.inertia_,

        # Retrieve the number of training iterations
        "Iterations": model.n_iter_,

        # Calculate the smallest validation cluster size
        # Include zero if a cluster receives no validation bookings
        "Smallest": np.bincount(
            labels,
            minlength=model.n_clusters
        ).min()
    }


# ============================================================
# 2. Define and perform hyperparameter tuning
# ============================================================

def tune_kmeans(X_train, X_val):
    """
    Perform a systematic grid search over 54 configurations.

    Preserve the existing training and validation split.
    """

    # Define the hyperparameter search space
    grid = {

        # Investigate different numbers of booking segments
        "n_clusters": list(range(2, 11)),

        # Compare two centroid initialization methods
        "init": ["k-means++", "random"],

        # Compare different numbers of initialization attempts
        "n_init": [5, 10, 20]
    }

    # Total configurations = 9 x 2 x 3 = 54

    # Combine training and validation feature matrices
    # PredefinedSplit preserves their original roles
    X = np.vstack([X_train, X_val])

    # Define the original training and validation split
    # -1 means the observation always belongs to training
    #  0 means the observation belongs to the validation fold
    split = PredefinedSplit(
        [-1] * len(X_train) + [0] * len(X_val)
    )

    # Create the GridSearchCV object
    search = GridSearchCV(

        # Keep the remaining baseline parameters fixed
        KMeans(
            max_iter=300,
            tol=1e-4,
            random_state=42,
            algorithm="lloyd"
        ),

        # Hyperparameter combinations to investigate
        param_grid=grid,

        # Use the custom clustering evaluation function
        scoring=evaluate,

        # Preserve the existing training and validation split
        cv=split,

        # Prevent automatic retraining on combined data
        refit=False,

        # Evaluate one configuration at a time
        n_jobs=1,

        # Display errors encountered during tuning
        error_score="raise",

        # Display search progress
        verbose=1
    )

    # Train and evaluate all 54 configurations
    search.fit(X)

    # Retrieve the complete grid search results
    scores = search.cv_results_


    # ========================================================
    # 3. Organize hyperparameter search results
    # ========================================================

    # GridSearchCV uses "test" for its held-out fold.
    # Here, this fold contains our validation observations.

    trials = pd.DataFrame({

        # Investigated hyperparameters
        "Clusters": scores["param_n_clusters"],

        "Initialization": scores["param_init"],

        "N_Init": scores["param_n_init"],

        # Training results
        "Training_Inertia": scores["mean_test_Inertia"],

        "Iterations": scores["mean_test_Iterations"],

        "Fit_Seconds": scores["mean_fit_time"],

        # Validation metrics
        "Validation_Silhouette":
            scores["mean_test_Silhouette"],

        "Validation_DBI":
            scores["mean_test_DBI"],

        # Record the smallest validation cluster
        "Smallest_Validation_Cluster":
            scores["mean_test_Smallest"]
    })


    # ========================================================
    # 4. Rank the investigated configurations
    # ========================================================

    # Primary criterion: maximize Silhouette Score
    # Secondary criterion: minimize DBI when Silhouette ties
    # Final tie-breaker: prefer fewer initialization attempts

    return trials.sort_values(

        [
            "Validation_Silhouette",
            "Validation_DBI",
            "N_Init"
        ],

        ascending=[False, True, True],

        # Reset row numbering after sorting
        ignore_index=True
    )


# ============================================================
# 5. Select the best eligible configuration
# ============================================================

def select_best(trials, n_val):
    """
    Select the highest-ranked configuration satisfying
    the minimum validation cluster size requirement.

    Keep every configuration for reporting and elbow analysis.
    """

    # Require each cluster to contain at least 2% of validation
    # bookings to prioritize broad customer segments
    minimum = int(np.ceil(0.02 * n_val))

    # Record the minimum required number of bookings
    trials["Minimum_Required"] = minimum

    # Identify configurations satisfying the size constraint
    trials["Eligible"] = (
        trials["Smallest_Validation_Cluster"] >= minimum
    )

    # Keep eligible configurations for model selection
    eligible = trials[trials["Eligible"]]

    # Handle the case where no configuration meets the requirement
    if eligible.empty:
        raise ValueError(
            "No configuration meets the 2% minimum cluster size."
        )

    # Return the highest-ranked eligible configuration
    return eligible.iloc[0]


# ============================================================
# 6. Implement the Elbow Method
# ============================================================

def save_elbow(X_train, trials, OUT):
    """
    Investigate the relationship between the number of clusters
    and training inertia while keeping other parameters fixed.
    """

    # Train K-Means with one cluster for the elbow curve
    # Silhouette and DBI are undefined for one cluster
    one, _ = train_kmeans(X_train, k=1)

    # Keep initialization settings fixed to isolate
    # the effect of changing the number of clusters
    fixed = trials[
        (trials["Initialization"] == "k-means++") &
        (trials["N_Init"] == 10)
    ]

    # Arrange configurations in ascending order of K
    fixed = fixed.sort_values("Clusters")

    # Combine K=1 with existing results for K=2 through K=10
    elbow = pd.DataFrame({

        "Clusters":
            [1] + fixed["Clusters"].tolist(),

        "Training_Inertia":
            [one.inertia_] + fixed["Training_Inertia"].tolist()
    })

    # Save numerical results for the Elbow Method
    elbow.to_csv(
        OUT / "kmeans_elbow.csv",
        index=False
    )


    # ========================================================
    # 7. Create the Elbow Method graph
    # ========================================================

    # Create a figure and plotting area
    fig, ax = plt.subplots(figsize=(8, 5))

    # Plot training inertia against the number of clusters
    ax.plot(
        elbow["Clusters"],
        elbow["Training_Inertia"],
        marker="o"
    )

    # Define graph labels and title
    ax.set(
        xticks=elbow["Clusters"],
        xlabel="Number of clusters (k)",
        ylabel="Training inertia",
        title="K-Means elbow method"
    )

    # Add a light grid to improve readability
    ax.grid(alpha=0.25)

    # Adjust graph spacing
    fig.tight_layout()

    # Save the Elbow Method visualization
    fig.savefig(
        OUT / "kmeans_elbow.png",
        dpi=200
    )

    # Release the figure from memory
    plt.close(fig)


# ============================================================
# 8. Compare baseline and tuned configurations
# ============================================================

def save_comparison(trials, best, OUT):
    """
    Compare baseline and tuned configurations using
    existing grid search results.

    Generate Silhouette and DBI graphs for each eligible K.
    """

    # Retrieve the exact original K-Means baseline configuration
    # K=3, initialization=k-means++, n_init=10
    baseline = trials.query(
        "Clusters == 3 and "
        "Initialization == 'k-means++' and "
        "N_Init == 10"
    )

    # Retrieve the baseline and selected tuned configuration
    comparison = trials.loc[
        [baseline.index[0], best.name]
    ].copy()

    # Identify the version of each configuration
    comparison.insert(
        0,
        "Version",
        ["Baseline", "Tuned"]
    )

    # Save the baseline-versus-tuned comparison
    comparison.to_csv(
        OUT / "kmeans_comparison.csv",
        index=False
    )

    # Display the comparison table
    print("\nK-Means Baseline vs Tuned")
    print(comparison.round(4).to_string(index=False))


    # ========================================================
    # 9. Select the best eligible configuration for each K
    # ========================================================

    # Retain configurations satisfying the 2% constraint
    eligible = trials[trials["Eligible"]]

    # Trials are already ranked by Silhouette, DBI and N_Init
    # Keep the highest-ranked configuration for each K
    points = eligible.drop_duplicates("Clusters")

    # Use the number of clusters as the DataFrame index
    points = points.set_index("Clusters")

    # Include all investigated K values on the graph
    # Ineligible K values will have missing metric values
    points = points.reindex(
        sorted(trials["Clusters"].unique())
    )

    # Retrieve the automatically selected number of clusters
    k = int(best["Clusters"])


    # ========================================================
    # 10. Visualize Silhouette and DBI against K
    # ========================================================

    # Create two graphs beside each other
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.3)
    )

    # Add a title for the complete figure
    fig.suptitle(
        "K-Means validation scores by cluster count",
        fontsize=15,
        weight="bold"
    )

    # Define evaluation metrics and their graph titles
    metrics = [

        (
            "Validation_Silhouette",
            "Silhouette (higher is better)"
        ),

        (
            "Validation_DBI",
            "Davies-Bouldin index (lower is better)"
        )
    ]

    # Create one graph for each evaluation metric
    for ax, (metric, title) in zip(axes, metrics):

        # Plot the metric against the number of clusters
        ax.plot(
            points.index,
            points[metric],
            "o-",
            color="#176980"
        )

        # Highlight the selected number of clusters
        ax.axvline(
            k,
            color="#bd4e19",
            linestyle="--",
            linewidth=1
        )

        # Highlight the selected model's metric value
        ax.scatter(
            k,
            best[metric],
            s=90,
            color="#bd4e19",
            zorder=3
        )

        # Define graph labels and title
        ax.set(
            xticks=points.index,
            xlabel="Number of clusters (k)",
            title=title
        )

        # Add vertical spacing around the plotted values
        ax.margins(y=0.16)

        # Add horizontal grid lines
        ax.grid(axis="y", alpha=0.25)

        # Remove unnecessary graph borders
        ax.spines[["top", "right"]].set_visible(False)

    # Identify K values with no eligible configuration
    missing = points.index[
        points["Validation_Silhouette"].isna()
    ].tolist()

    # Create a short explanation below the graphs
    note = (
        f"Best eligible configuration per k"
        f"   •   Selected k = {k}"
    )

    # Include rejected K values if they exist
    if missing:
        note += (
            "   •   No eligible configuration for k = "
            + ", ".join(map(str, missing))
        )

    # Display the explanatory text
    fig.text(
        0.5,
        0.035,
        note,
        ha="center",
        color="#34475b"
    )

    # Adjust graph spacing
    fig.tight_layout(
        rect=[0, 0.07, 1, 0.98]
    )

    # Save the evaluation metrics graph
    fig.savefig(
        OUT / "kmeans_metrics_by_k.png",
        dpi=180
    )

    # Release the figure from memory
    plt.close(fig)


# ============================================================
# 11. Run the complete tuning experiment
# ============================================================

def main():

    # Import existing preprocessing and original booking data
    from src.clustering.preprocessing import (
        X_train, X_val, ROOT, OUT, df, train,
        features, num, cat, cap, scaler, encoder
    )

    # Limit CPU threads and distance calculation working memory
    # All validation bookings still contribute to the metrics
    with threadpool_limits(limits=1), config_context(
        working_memory=128
    ):

        # Record the starting time of the hyperparameter search
        start = perf_counter()

        # Perform the complete hyperparameter search
        trials = tune_kmeans(X_train, X_val)

        # Calculate the total hyperparameter search time
        search_time = perf_counter() - start

        # Select the highest-ranked eligible configuration
        best = select_best(trials, len(X_val))

        # Save all 54 configurations, including rejected ones
        trials.to_csv(
            OUT / "kmeans_tuning_search.csv",
            index=False
        )

        # Display the number of investigated configurations
        print("\nHyperparameter Search Summary")

        print("Total configurations:", len(trials))

        print("Eligible configurations:",
              trials["Eligible"].sum())

        print("Rejected configurations:",
              (~trials["Eligible"]).sum())

        print("Minimum required cluster size:",
              best["Minimum_Required"])

        # Display the five highest-ranked eligible configurations
        print("\nTop 5 Eligible K-Means Configurations")

        print(
            trials[trials["Eligible"]]
            .head()
            .to_string(index=False)
        )

        # Generate Elbow Method graph and numerical results
        save_elbow(X_train, trials, OUT)

        # Generate comparison CSV and evaluation metric graphs
        save_comparison(trials, best, OUT)


        # ====================================================
        # 12. Train the selected K-Means model
        # ====================================================

        # Retrieve the selected number of clusters
        k = int(best["Clusters"])

        # Reuse the baseline training function
        # with the selected hyperparameters
        model, training_time = train_kmeans(

            X_train,

            k=k,

            init=best["Initialization"],

            n_init=int(best["N_Init"])
        )

        # Evaluate the final trained model on validation data
        scores = evaluate(model, X_val)

        # Verify that the final model still satisfies
        # the minimum cluster size requirement
        if scores["Smallest"] < best["Minimum_Required"]:

            raise ValueError(
                "Refitted model failed the minimum cluster size check."
            )


    # ============================================================
    # 13. Obtain final cluster assignments
    # ============================================================

    # Retrieve cluster assignments for training observations
    train_labels = model.labels_

    # Assign validation bookings to their nearest learned centroid
    val_labels = model.predict(X_val)


    # ============================================================
    # 14. Save final tuned model results
    # ============================================================

    # Store the selected hyperparameters and evaluation results
    results = pd.DataFrame([{

        # Model information
        "Model": "K-Means",
        "Version": "Tuned",
        "Training_Samples": len(X_train),
        "Validation_Samples": len(X_val),
        "Number_of_Features": X_train.shape[1],

        # Selected hyperparameters
        "Clusters": k,
        "Initialization": model.init,
        "N_Init": model.n_init,
        "Max_Iterations": model.max_iter,
        "Tolerance": model.tol,
        "Random_State": model.random_state,
        "Algorithm": model.algorithm,

        # Training results
        "Iterations": model.n_iter_,
        "Training_Inertia": model.inertia_,
        "Training_Time_Seconds": training_time,
        "Search_Time_Seconds": search_time,

        # Validation evaluation metrics
        "Validation_Silhouette": scores["Silhouette"],
        "Validation_DBI": scores["DBI"],

        # Minimum cluster size verification
        "Minimum_Required": int(best["Minimum_Required"]),
        "Smallest_Validation_Cluster": int(scores["Smallest"])
    }])

    # Export final tuned model results
    results.to_csv(
        OUT / "kmeans_tuned_results.csv",
        index=False
    )

    # Display selected configuration and performance
    print("\nK-Means Tuned Results")
    print(results.iloc[0].to_string())


    # ============================================================
    # 15. Calculate and save cluster distributions
    # ============================================================

    # Count training bookings assigned to each cluster
    train_counts = np.bincount(
        train_labels,
        minlength=k
    )

    # Count validation bookings assigned to each cluster
    val_counts = np.bincount(
        val_labels,
        minlength=k
    )

    # Calculate training cluster percentages
    train_percentages = (
        100 * train_counts / len(train_labels)
    )

    # Calculate validation cluster percentages
    val_percentages = (
        100 * val_counts / len(val_labels)
    )

    # Store cluster sizes and percentages
    distribution = pd.DataFrame({

        "Cluster": range(k),

        "Training_Count": train_counts,

        "Training_Percentage": train_percentages,

        "Validation_Count": val_counts,

        "Validation_Percentage": val_percentages
    })

    # Export cluster distributions
    distribution.to_csv(
        OUT / "kmeans_tuned_distribution.csv",
        index=False
    )

    # Display cluster distributions
    print("\nCluster Distribution")
    print(distribution.round(2).to_string(index=False))


    # ============================================================
    # 16. Calculate numerical cluster profiles
    # ============================================================

    # Retrieve training bookings in their original measurement units
    profile_data = df.loc[train.index, features].copy()

    # Apply the same ADR treatment used during preprocessing
    profile_data["ADR"] = profile_data["ADR"].clip(
        upper=cap
    )

    # Attach tuned model cluster assignments
    profile_data["Cluster"] = train_labels

    # Group training bookings by their assigned cluster
    groups = profile_data.groupby("Cluster")

    # Calculate numerical means
    cluster_means = groups[num].mean()

    # Calculate numerical medians
    cluster_medians = groups[num].median()

    # Display numerical means
    print("\nCluster Numerical Means")
    print(cluster_means.round(2).to_string())

    # Display numerical medians
    print("\nCluster Numerical Medians")
    print(cluster_medians.round(2).to_string())

    # Save numerical means
    cluster_means.to_csv(
        OUT / "kmeans_tuned_means.csv"
    )

    # Save numerical medians
    cluster_medians.to_csv(
        OUT / "kmeans_tuned_medians.csv"
    )


    # ============================================================
    # 17. Calculate categorical cluster profiles
    # ============================================================

    # Create an empty list for categorical results
    categorical_results = []

    # Loop through each occupied training cluster
    for i, cluster_data in groups:

        # Loop through each categorical feature
        for feature in cat:

            # Calculate the frequency of each category
            counts = cluster_data[feature].value_counts(
                dropna=False
            )

            # Store the most common category and its percentage
            categorical_results.append({

                "Cluster": i,

                "Feature": feature,

                "Most_Common_Category": counts.idxmax(),

                "Percentage":
                    100 * counts.max() / len(cluster_data)
            })

    # Convert categorical results into a DataFrame
    categorical_profile = pd.DataFrame(categorical_results)

    # Display categorical profiles
    print("\nCluster Categorical Profiles")
    print(categorical_profile.round(2).to_string(index=False))

    # Export categorical cluster profiles
    categorical_profile.to_csv(
        OUT / "kmeans_tuned_categorical.csv",
        index=False
    )


    # ============================================================
    # 18. Visualize tuned clusters using PCA
    # ============================================================

    # PCA is used only for visualization
    # Training and evaluation use all transformed features
    plot_clusters(
        X_train,
        X_val,
        val_labels,
        "K-Means Tuned - Validation Bookings",
        OUT / "kmeans_tuned_pca.png"
    )


    # ============================================================
    # 19. Save the trained model and preprocessing artifacts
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

    }, artifacts / "kmeans_tuned.joblib")

    # Confirm successful completion
    print("\nK-Means tuning completed successfully.")


# ============================================================
# Run the tuning experiment only when executed directly
# ============================================================

if __name__ == "__main__":
    main()