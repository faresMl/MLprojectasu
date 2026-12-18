

# ============================================================
# Import required libraries
# ============================================================

# Measure model training time
from time import perf_counter

# Save the trained model and preprocessing objects
import joblib

# Perform numerical calculations
import numpy as np

# Organize and export results
import pandas as pd

# Import clustering evaluation metrics
from sklearn.metrics import davies_bouldin_score, silhouette_score

# Import the Gaussian Mixture Model algorithm
from sklearn.mixture import GaussianMixture


# ============================================================
# 1. Create and train the GMM model
# ============================================================

def train_gmm(X_train, k=3, covariance_type="diag",
              n_init=1, reg_covar=1e-6):
    """
    Train a Gaussian Mixture Model and measure training time.

    The function can be reused during hyperparameter tuning.

    Returns the trained model and training time in seconds.
    """

    # Create the GMM model
    model = GaussianMixture(
        n_components=k,                   # Number of Gaussian components
        covariance_type=covariance_type,  # Covariance matrix structure
        init_params="kmeans",             # Initialize using K-Means
        n_init=n_init,                    # Number of initialization attempts
        max_iter=100,                     # Maximum EM iterations
        tol=1e-3,                         # Convergence tolerance
        reg_covar=reg_covar,              # Regularize covariance matrices
        random_state=42                   # Ensure reproducibility
    )

    # Record the starting time
    start_time = perf_counter()

    # Train the model using Expectation-Maximization
    model.fit(X_train)

    # Calculate training time in seconds
    training_time = perf_counter() - start_time

    # Return the trained model and training time
    return model, training_time


# ============================================================
# 2. Run the baseline experiment
# ============================================================

def main():

    # Import preprocessing inside main to avoid running the
    # preprocessing pipeline when importing train_gmm for tuning
    from src.clustering.preprocessing import (
        ROOT, OUT, X_train, X_val, df, train,
        features, num, cat, cap, scaler, encoder
    )

    # Import the shared PCA visualization function
    from src.clustering.visualization import plot_clusters

    # Identify known outcome variables that may cause leakage
    outcomes = {
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate"
    }

    # Prevent known booking outcomes from entering clustering
    if outcomes.intersection(features):
        raise ValueError(
            "Remove booking outcomes from clustering features."
        )

    # Train GMM using the baseline hyperparameters
    model, training_time = train_gmm(X_train)

    # Check whether the EM algorithm reached convergence
    if not model.converged_:
        print("Warning: EM did not converge. "
              "Review the fit before comparison.")


    # ============================================================
    # 3. Obtain cluster assignments and membership probabilities
    # ============================================================

    # Assign each training booking to its most probable component
    train_labels = model.predict(X_train)

    # Assign each validation booking to its most probable component
    val_labels = model.predict(X_val)

    # Calculate membership probabilities for validation bookings
    val_probabilities = model.predict_proba(X_val)

    # Get the highest membership probability for each booking
    max_probability = val_probabilities.max(axis=1)

    # Calculate percentage of bookings with at least 99% confidence
    high_confidence_pct = 100 * np.mean(max_probability >= 0.99)


    # ============================================================
    # 4. Calculate evaluation metrics
    # ============================================================

    # Count the distinct predicted validation clusters
    n_groups = len(np.unique(val_labels))

    # Silhouette and DBI require at least two distinct clusters
    # and fewer clusters than the number of observations
    if not 2 <= n_groups < len(val_labels):
        raise ValueError(
            "Validation labels do not support Silhouette or DBI."
        )

    # Calculate validation Silhouette Score (higher is better)
    silhouette = silhouette_score(
        X_val,
        val_labels,
        metric="euclidean"
    )

    # Calculate validation Davies-Bouldin Index (lower is better)
    dbi = davies_bouldin_score(X_val, val_labels)

    # Calculate Akaike Information Criterion (lower is better)
    aic = model.aic(X_train)

    # Calculate Bayesian Information Criterion (lower is better)
    bic = model.bic(X_train)

    # Calculate average validation log-likelihood (higher is better)
    val_log_likelihood = model.score(X_val)


    # ============================================================
    # 5. Display and save model parameters and evaluation results
    # ============================================================

    # Store baseline configuration and performance in one row
    results = pd.DataFrame([{

        # Model information
        "Model": "GMM",
        "Version": "Baseline",
        "Training_Samples": len(X_train),
        "Validation_Samples": len(X_val),
        "Number_of_Features": X_train.shape[1],

        # Model hyperparameters
        "Clusters": model.n_components,
        "Covariance_Type": model.covariance_type,
        "Initialization": model.init_params,
        "N_Init": model.n_init,
        "Max_Iterations": model.max_iter,
        "Tolerance": model.tol,
        "Reg_Covar": model.reg_covar,
        "Random_State": model.random_state,
        "Algorithm": "EM",

        # Training results
        "Converged": model.converged_,
        "Iterations": model.n_iter_,
        "Training_Time_Seconds": training_time,
        "Training_Lower_Bound": model.lower_bound_,
        "Training_AIC": aic,
        "Training_BIC": bic,

        # Validation metrics
        "Validation_Avg_Log_Likelihood": val_log_likelihood,
        "Validation_Silhouette": silhouette,
        "Validation_DBI": dbi,
        "Validation_High_Confidence_Pct": high_confidence_pct
    }])

    # Display all model parameters and evaluation results
    print("\nGMM Baseline Results")
    print(results.iloc[0].to_string())

    # Display learned mixing weights
    print("Mixing weights:", model.weights_)

    # Display cluster assignment dimensions
    print("Training labels shape:", train_labels.shape)
    print("Validation labels shape:", val_labels.shape)
    print("Validation probabilities shape:", val_probabilities.shape)

    # Display learned parameter dimensions
    print("Means shape:", model.means_.shape)
    print("Covariances shape:", model.covariances_.shape)

    # Display the first five membership probabilities and labels
    print("\nFirst five validation probabilities and labels")
    print(val_probabilities[:5].round(4))
    print(val_labels[:5])

    # Export evaluation results to CSV
    results.to_csv(
        OUT / "gmm_baseline_results.csv",
        index=False
    )


    # ============================================================
    # 6. Calculate and save cluster distributions
    # ============================================================

    # Get the number of Gaussian components
    k = model.n_components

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
    train_percentages = 100 * train_counts / len(train_labels)

    # Calculate validation cluster percentages
    val_percentages = 100 * val_counts / len(val_labels)

    # Convert learned mixing weights into percentages
    mixing_percentages = 100 * model.weights_

    # Store hard cluster assignments and soft mixing weights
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

    # Export cluster distributions to CSV
    distribution.to_csv(
        OUT / "gmm_baseline_distribution.csv",
        index=False
    )


    # ============================================================
    # 7. Calculate numerical cluster profiles
    # ============================================================

    # Retrieve training bookings in their original measurement units
    profile_data = df.loc[train.index, features].copy()

    # Apply the same ADR cap used during preprocessing
    profile_data["ADR"] = profile_data["ADR"].clip(upper=cap)

    # Attach the predicted cluster to each training booking
    profile_data["Cluster"] = train_labels

    # Group training bookings according to their predicted cluster
    groups = profile_data.groupby("Cluster")

    # Calculate numerical means for each cluster
    cluster_means = groups[num].mean()

    # Calculate medians to reduce sensitivity to extreme values
    cluster_medians = groups[num].median()

    # Display numerical means
    print("\nCluster Numerical Means")
    print(cluster_means.round(2).to_string())

    # Display numerical medians
    print("\nCluster Numerical Medians")
    print(cluster_medians.round(2).to_string())

    # Save numerical means while preserving the cluster ID
    cluster_means.to_csv(
        OUT / "gmm_baseline_means.csv"
    )

    # Save numerical medians while preserving the cluster ID
    cluster_medians.to_csv(
        OUT / "gmm_baseline_medians.csv"
    )


    # ============================================================
    # 8. Calculate categorical cluster profiles
    # ============================================================

    # Create an empty list to store categorical results
    categorical_results = []

    # Loop through each occupied training cluster
    for i, cluster_data in groups:

        # Loop through each categorical feature
        for feature in cat:

            # Count the frequency of each category
            counts = cluster_data[feature].value_counts(
                dropna=False
            )

            # Store the most common category and its percentage
            categorical_results.append({
                "Cluster": i,
                "Feature": feature,
                "Most_Common_Category": counts.idxmax(),
                "Percentage": 100 * counts.max() / len(cluster_data)
            })

    # Convert categorical results into a DataFrame
    categorical_profile = pd.DataFrame(categorical_results)

    # Display categorical cluster profiles
    print("\nCluster Categorical Profiles")
    print(categorical_profile.round(2).to_string(index=False))

    # Export categorical profiles to CSV
    categorical_profile.to_csv(
        OUT / "gmm_baseline_categorical.csv",
        index=False
    )

    # Store complete categorical distributions for deeper analysis
    shares = []

    # Loop through all categorical features
    for feature in cat:

        # Count every category within each cluster
        counts = groups[feature].value_counts(
            dropna=False
        ).rename("Count")

        # Convert the counts into a DataFrame
        table = counts.reset_index().rename(
            columns={feature: "Category"}
        )

        # Store the name of the categorical feature
        table["Feature"] = feature

        # Calculate each category's percentage within its cluster
        table["Percentage"] = (
            100 * table["Count"]
            / table["Cluster"].map(groups.size())
        )

        # Add the current feature's distribution to the list
        shares.append(table)

    # Combine and export all categorical distributions
    pd.concat(shares, ignore_index=True).to_csv(
        OUT / "gmm_baseline_category_shares.csv",
        index=False
    )


    # ============================================================
    # 9. Visualize clusters and record feature representation
    # ============================================================

    # Visualize validation clusters using the shared PCA function
    # PCA is used only for visualization
    plot_clusters(
        X_train,
        X_val,
        val_labels,
        "GMM Baseline - Validation Bookings",
        OUT / "gmm_baseline_pca.png"
    )

    # Retrieve the names of one-hot encoded categorical features
    encoded_names = encoder.get_feature_names_out(cat).tolist()

    # Record the exact feature order and preprocessing methods
    feature_info = pd.DataFrame({

        "Feature": list(num) + encoded_names,

        "Transform": (
            ["StandardScaler"] * len(num)
            + ["OneHotEncoder"] * len(encoded_names)
        )
    })

    # Record the additional ADR outlier treatment
    feature_info.loc[
        feature_info["Feature"] == "ADR",
        "Transform"
    ] = f"Clip upper at {cap} then StandardScaler"

    # Export feature representation information
    feature_info.to_csv(
        OUT / "gmm_baseline_features.csv",
        index=False
    )


    # ============================================================
    # 10. Save the trained model and preprocessing artifacts
    # ============================================================

    # Define the directory used to store trained models
    artifacts = ROOT / "artifacts"

    # Create the directory if it does not already exist
    artifacts.mkdir(parents=True, exist_ok=True)

    # Save the trained model and fitted preprocessing objects
    # Future bookings must undergo the same feature engineering
    joblib.dump({

        "model": model,
        "scaler": scaler,
        "encoder": encoder,
        "num": num,
        "cat": cat,
        "adr_cap": cap

    }, artifacts / "gmm_baseline.joblib")

    # Confirm successful completion
    print("\nGMM baseline results and model saved.")


# ============================================================
# Run the baseline experiment only when executed directly
# ============================================================

if __name__ == "__main__":
    main()