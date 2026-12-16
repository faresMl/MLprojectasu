# Standard Python library
from time import perf_counter

# Data analysis libraries
import numpy as np
import pandas as pd

# Machine learning algorithm and evaluation metrics
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Shared clustering visualization function
from src.clustering.visualization import plot_clusters


def main():

    # Import preprocessed data and original booking information
    from src.clustering.preprocessing import (
        X_train, X_val, OUT, df, train, features, num, cat
    )

    # 1. Create the baseline K-Means model
    model = KMeans(
        n_clusters=3,          # Initial number of clusters
        init="k-means++",      # Improve initial centroid selection
        n_init=10,             # Try 10 different initializations
        max_iter=300,          # Maximum iterations per initialization
        tol=1e-4,              # Convergence tolerance
        random_state=42,       # Reproducible initialization
        algorithm="lloyd"      # Standard K-Means algorithm
    )

    # 2. Train the model and measure training time
    start_time = perf_counter()

    model.fit(X_train)

    training_time = perf_counter() - start_time

    # 3. Get cluster assignments
    train_labels = model.labels_
    val_labels = model.predict(X_val)

    # 4. Evaluate the model on validation data
    silhouette = silhouette_score(
        X_val, val_labels, metric="euclidean"
    )

    dbi = davies_bouldin_score(X_val, val_labels)

    # 5. Calculate cluster sizes
    train_counts = np.bincount(
        train_labels, minlength=model.n_clusters
    )

    val_counts = np.bincount(
        val_labels, minlength=model.n_clusters
    )

    # 6. Calculate cluster percentages
    train_percentages = (train_counts / len(train_labels)) * 100
    val_percentages = (val_counts / len(val_labels)) * 100

    # 7. Display model results
    print("\nK-Means Baseline Results")

    print("Training samples:", X_train.shape[0])
    print("Validation samples:", X_val.shape[0])
    print("Number of features:", X_train.shape[1])
    print("Number of clusters:", model.n_clusters)
    print("Centroids shape:", model.cluster_centers_.shape)
    print("Iterations:", model.n_iter_)
    print("Training inertia:", round(model.inertia_, 4))
    print("Training time:", round(training_time, 4), "seconds")

    # 8. Display validation metrics
    print("\nValidation Metrics")

    print("Silhouette Score:", round(silhouette, 4))
    print("Davies-Bouldin Index:", round(dbi, 4))

    # 9. Display training cluster distribution
    print("\nTraining Cluster Distribution")

    for i in range(model.n_clusters):
        print(f"Cluster {i}: {train_counts[i]} bookings "
              f"({train_percentages[i]:.2f}%)")

    # 10. Display validation cluster distribution
    print("\nValidation Cluster Distribution")

    for i in range(model.n_clusters):
        print(f"Cluster {i}: {val_counts[i]} bookings "
              f"({val_percentages[i]:.2f}%)")

    # 11. Save baseline parameters and evaluation results
    results = pd.DataFrame([{
        "Model": "K-Means",
        "Version": "Baseline",
        "Training_Samples": X_train.shape[0],
        "Validation_Samples": X_val.shape[0],
        "Number_of_Features": X_train.shape[1],
        "Clusters": model.n_clusters,
        "Initialization": model.init,
        "N_Init": model.n_init,
        "Max_Iterations": model.max_iter,
        "Tolerance": model.tol,
        "Random_State": model.random_state,
        "Algorithm": model.algorithm,
        "Iterations": model.n_iter_,
        "Training_Inertia": model.inertia_,
        "Training_Time_Seconds": training_time,
        "Validation_Silhouette": silhouette,
        "Validation_DBI": dbi
    }])

    # Export model results to CSV
    results.to_csv(
        OUT / "kmeans_baseline_results.csv",
        index=False
    )

    # 12. Save cluster distribution
    distribution = pd.DataFrame({
        "Cluster": range(model.n_clusters),
        "Training_Count": train_counts,
        "Training_Percentage": train_percentages,
        "Validation_Count": val_counts,
        "Validation_Percentage": val_percentages
    })

    distribution.to_csv(
        OUT / "kmeans_baseline_distribution.csv",
        index=False
    )

    print("\nK-Means baseline results saved successfully.")

    # 13. Retrieve original unscaled training data for interpretation
    profile_data = df.loc[train.index, features].copy()

    # Attach cluster assignments to the original bookings
    profile_data["Cluster"] = train_labels

    # 14. Calculate numerical cluster profiles
    cluster_means = profile_data.groupby("Cluster")[num].mean()

    cluster_medians = profile_data.groupby("Cluster")[num].median()

    # 15. Display numerical cluster profiles
    print("\nCluster Numerical Means")
    print(cluster_means.round(2).to_string())

    print("\nCluster Numerical Medians")
    print(cluster_medians.round(2).to_string())

    # 16. Save numerical cluster profiles
    cluster_means.to_csv(
        OUT / "kmeans_baseline_means.csv"
    )

    cluster_medians.to_csv(
        OUT / "kmeans_baseline_medians.csv"
    )

    print("\nNumerical cluster profiles saved successfully.")

    # 17. Calculate categorical cluster profiles
    categorical_results = []

    # Loop through each cluster
    for i in range(model.n_clusters):

        # Select bookings belonging to the current cluster
        cluster_data = profile_data[profile_data["Cluster"] == i]

        # Loop through each categorical feature
        for feature in cat:

            # Count the frequency of each category
            counts = cluster_data[feature].value_counts()

            # Identify the most frequent category
            mode = counts.idxmax()

            # Calculate its percentage within the cluster
            percentage = (counts.max() / len(cluster_data)) * 100

            # Store the results
            categorical_results.append({
                "Cluster": i,
                "Feature": feature,
                "Most_Common_Category": mode,
                "Percentage": percentage
            })

    # 18. Convert categorical results into a DataFrame
    categorical_profile = pd.DataFrame(categorical_results)

    # 19. Display categorical profiles
    print("\nCluster Categorical Profiles")
    print(categorical_profile.round(2).to_string(index=False))

    # 20. Save categorical profiles
    categorical_profile.to_csv(
        OUT / "kmeans_baseline_categorical.csv",
        index=False
    )

    print("\nCategorical cluster profiles saved successfully.")

    # 21. Visualize validation clusters using PCA
    plot_clusters(
        X_train,
        X_val,
        val_labels,
        "K-Means Baseline - Validation Bookings",
        OUT / "kmeans_baseline_pca.png"
    )

    print("\nK-Means baseline completed successfully.")


# Run the model only when this file is executed directly
if __name__ == "__main__":
    main()