# DBSCAN: Density-Based Spatial Clustering of Applications with Noise.
#
# Unsupervised learning algorithm that identifies dense regions
# without specifying the number of clusters beforehand.
#
# Unlike K-Means, DBSCAN does not minimize distances to centroids.
# It expands clusters through connected dense neighborhoods.
#
# Main advantages:
#   - Automatically discovers the number of clusters.
#   - Can identify irregularly shaped clusters.
#   - Detects isolated observations as noise.



from time import perf_counter  # High-resolution timer for measuring execution time.

# Data analysis and model saving libraries
import joblib       
import numpy as np  
import pandas as pd 

# Save plots to files without opening a window (safe from the CLI)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Machine learning algorithm and evaluation metrics
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


# I set MAX_NEIGHBORS to 1,500 as a computational restriction to prevent excessive memory consumption during DBSCAN hyperparameter tuning.
MAX_NEIGHBORS = 1500


# Limit Silhouette evaluation to 20,000 samples to reduce
# computational cost and use a fixed seed for reproducibility.
SILHOUETTE_SAMPLE = 20000
SEED = 42



# ============================================================
# 1. LOAD THE SHARED PREPROCESSING
# ============================================================

def load_preprocessing():
    """
    Return the same matrices and fitted objects used by K-Means and GMM.

    Imported inside a function so that importing this module (for example
    from model_c_tuned.py) does not run preprocessing twice.
    """

    from src.clustering import preprocessing as p

    

    return {
        "X_train": p.X_train,
        "X_val": p.X_val,
        "X_test": p.X_test,
        "ROOT": p.ROOT,
        "OUT": p.OUT,
        "df": p.df,
        "train": p.train,
        "features": p.features,
        "num": p.num,
        "cat": p.cat,
        "cap": p.cap,
        "scaler": p.scaler,
        "encoder": p.encoder,
    }



# ============================================================
# 2. K-DISTANCE PLOT (HOW EPS IS CHOSEN)
# ============================================================

def k_distances(X, k, n=5000):

    # Select reproducible random query points.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)

    # Find k nearest neighbours using all training data.
    nn = NearestNeighbors(n_neighbors=k).fit(X)
    dist, _ = nn.kneighbors(X[idx])

    # Return sorted k-th neighbour distances.
    return np.sort(dist[:, -1])


def find_knee(d):

    # Normalize positions and distances.
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / (d[-1] - d[0] + 1e-12)

    # Estimate eps using the maximum deviation from y = x.
    return float(d[np.argmax(x - y)])


def plot_k_distance(d, k, eps, path):

    # Plot sorted distances and the selected epsilon.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(d)

    ax.axhline(
        eps, color="red", linestyle="--",
        label=f"eps = {eps:.3f}"
    )

    ax.set_xlabel("Sampled points sorted by distance")
    ax.set_ylabel(f"Distance to {k}-th nearest neighbour")
    ax.set_title(f"DBSCAN k-distance plot (min_samples = {k})")
    ax.legend()
    ax.grid(alpha=0.25)

    # Save the figure and release plotting memory.
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# 3. TRAINING AND PREDICTION
# ============================================================

def avg_neighbors(X, eps, n=1000):
    """Estimate the average number of neighbours within eps."""

    # Select random query points for memory estimation.
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)

    # Find all neighbours within eps using the entire dataset.
    nn = NearestNeighbors(radius=eps).fit(X)
    graph = nn.radius_neighbors_graph(X[idx])

    # Return the average neighbourhood size.
    return float(graph.sum(axis=1).mean())


def train_dbscan(X_train, eps, min_samples):
    """Train DBSCAN with a memory guard."""

    # Estimate neighbourhood size and skip expensive configurations.
    neighbours = avg_neighbors(X_train, eps)

    if neighbours > MAX_NEIGHBORS:
        print(f"Skipped eps={eps:.4f}: about {neighbours:.0f} neighbours per "
              f"point (limit {MAX_NEIGHBORS}).")
        return None, 0.0

    # Initialize and train DBSCAN using Euclidean distance.
    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="euclidean"
    )

    # Measure fitting time.
    start = perf_counter()
    model.fit(X_train)

    return model, perf_counter() - start


def predict_dbscan(model, X):
    """Assign unseen points to existing clusters using nearest core points."""

    # Initialize all unseen points as noise.
    labels = np.full(len(X), -1, dtype=int)

    if len(model.core_sample_indices_) == 0:
        return labels

    # Find the nearest training core point.
    nn = NearestNeighbors(n_neighbors=1).fit(model.components_)
    dist, idx = nn.kneighbors(X)

    # Retrieve the cluster labels of training core points.
    core_labels = model.labels_[model.core_sample_indices_]

    # Assign a cluster only when the distance is within eps.
    close = dist[:, 0] <= model.eps
    labels[close] = core_labels[idx[close, 0]]

    return labels


# ============================================================
# 4. EVALUATION
# ============================================================

def evaluate(X, labels, prefix, scores=True):
    """Evaluate clustering quality with and without noise."""

    # Identify clustered points, excluding noise (-1).
    mask = labels != -1

    # Calculate cluster populations and number of clusters.
    _, sizes = np.unique(labels[mask], return_counts=True)
    k = len(sizes)

    # Record cluster count, noise percentage and smallest cluster size.
    # Initialize unavailable scores as NaN.
    r = {
        "Clusters": k,
        "Noise_pct": (~mask).mean() * 100,
        "Smallest_Cluster_pct": sizes.min() / len(X) * 100 if k else 0.0,
        "Silhouette": np.nan,
        "DBI": np.nan,
        "Silhouette_Noise_As_Cluster": np.nan,
    }

    # Evaluate valid solutions with 2–100 clusters.
    # The upper limit avoids expensive evaluation of micro-clusters.
    if scores and 2 <= k <= 100 and mask.sum() > k:

        # Silhouette: measures cluster cohesion and separation.
        # Exclude noise and sample up to 20,000 points to reduce cost.
        r["Silhouette"] = silhouette_score(
            X[mask], labels[mask],
            sample_size=min(SILHOUETTE_SAMPLE, int(mask.sum())),
            random_state=SEED
        )

        # DBI: compares within-cluster spread to between-cluster distance.
        # Lower is better. Uses all clustered points.
        r["DBI"] = davies_bouldin_score(X[mask], labels[mask])

        # Treat noise as an additional group for broader evaluation
        # and comparison with K-Means and GMM.
        if (~mask).any():
            r["Silhouette_Noise_As_Cluster"] = silhouette_score(
                X, labels,
                sample_size=min(SILHOUETTE_SAMPLE, len(X)),
                random_state=SEED
            )
        else:
            # Both scores are identical when no noise exists.
            r["Silhouette_Noise_As_Cluster"] = r["Silhouette"]

    # Skip quality scores for excessive cluster counts.
    elif scores and k > 100:
        print(f"{prefix}: {k} clusters found - scores not computed.")

    # I add the dataset name before each metric to distinguish training, validation and test results and prevent overwriting.
    return {f"{prefix}_{key}": value for key, value in r.items()}


# ============================================================
# 5. CLUSTER DISTRIBUTION, PROFILES AND PLOT
# ============================================================

def save_distribution(train_labels, val_labels, name, OUT):
    """Calculate and save cluster distributions."""

    # Collect all cluster IDs from training and validation.
    ids = np.union1d(np.unique(train_labels), np.unique(val_labels))

    # Count bookings in each cluster.
    table = pd.DataFrame({
        "Cluster": ids,
        "Training_Count": [(train_labels == i).sum() for i in ids],
        "Validation_Count": [(val_labels == i).sum() for i in ids],
    })

    # Calculate cluster percentages to compare dataset distributions.
    table["Training_Percentage"] = 100 * table["Training_Count"] / len(train_labels)
    table["Validation_Percentage"] = 100 * table["Validation_Count"] / len(val_labels)

    # Rename label -1 for readability.
    table["Cluster"] = table["Cluster"].map(lambda i: "Noise" if i == -1 else i)

    # Display and save the distribution results.
    print("\nCluster Distribution")
    print(table.round(2).to_string(index=False))

    table.to_csv(OUT / f"{name}_distribution.csv", index=False)


def save_profiles(data, labels, num, cat, name, OUT):
    """Generate numerical and categorical cluster profiles."""

    # Attach cluster labels to the original unscaled data.
    data = data.assign(Cluster=labels)
    noise = data["Cluster"] == -1

    # Report noise count and percentage.
    print(f"\nNoise bookings (not profiled): {noise.sum()} "
          f"({noise.mean() * 100:.2f}%)")

    # Group bookings by cluster, excluding noise.
    groups = data[~noise].groupby("Cluster")

    # Calculate cluster size, mean and median for numerical features.
    # Median is less sensitive to extreme values.
    numeric = pd.concat([
        groups.size().rename("Samples"),
        groups[num].mean().add_suffix("_mean"),
        groups[num].median().add_suffix("_median"),
    ], axis=1)

    # Identify the most common category and its percentage per cluster.
    rows = []
    for cluster, part in groups:
        for c in cat:

            share = part[c].value_counts(normalize=True, dropna=False)

            rows.append({
                "Cluster": cluster,
                "Feature": c,
                "Most_Common_Category": share.index[0],
                "Percentage": share.iloc[0] * 100,
            })

    categorical = pd.DataFrame(rows)

    # Display numerical and categorical cluster profiles.
    print("\nCluster Numerical Profile")
    print(numeric.round(2).to_string())
    print("\nCluster Categorical Profile")
    print(categorical.round(2).to_string(index=False))

    # Save profiles for business interpretation.
    numeric.to_csv(OUT / f"{name}_numerical_profile.csv")
    categorical.to_csv(OUT / f"{name}_categorical_profile.csv", index=False)

def plot_pca(X_train, X, labels, title, path):
    """Visualize clusters in two dimensions using PCA."""

    # PCA finds orthogonal directions capturing maximum data variance.
    # PC1 captures the most variance, followed by PC2.
    # Used only for visualization, not DBSCAN training.

    # Fit PCA on training data only to prevent data leakage.
    pca = PCA(n_components=2, random_state=SEED).fit(X_train)

    # Project the dataset onto the first two principal components.
    P = pca.transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    noise = labels == -1

    # Plot noise points in grey.
    ax.scatter(P[noise, 0], P[noise, 1], s=5, c="lightgrey", label="Noise")

    # Plot each cluster using a different color.
    clusters = np.unique(labels[~noise])
    for c in clusters:
        ax.scatter(P[labels == c, 0], P[labels == c, 1], s=5, alpha=0.6,
                   label=f"Cluster {c}")

    # Limit the legend to avoid overcrowding.
    if len(clusters) <= 10:
        ax.legend(markerscale=3)

    # Display the percentage of total variance captured by PC1 and PC2.
    # Visual overlap may not reflect separation in the full feature space.
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"{title} (PCA variance {pca.explained_variance_ratio_.sum():.1%})")

    # Save the visualization and release memory.
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# 6. BASELINE PARAMETERS
# ============================================================

def baseline_params(X_train, OUT, plot=True):
    """Select data-driven baseline parameters without validation tuning."""

    # Heuristic: min_samples = twice the processed feature count.
    # Higher dimensionality requires a stronger density criterion.
    min_samples = 2 * X_train.shape[1]

    # Estimate epsilon from the k-distance knee.
    d = k_distances(X_train, min_samples)
    eps = max(round(find_knee(d), 4), 0.0001)

    # Reduce epsilon by 10% until the estimated memory usage is acceptable.
    while avg_neighbors(X_train, eps) > MAX_NEIGHBORS:

        eps = round(eps * 0.9, 4)
        print(f"Reducing eps to {eps:.4f} for memory")

        if eps < 0.0001:
            raise MemoryError("No suitable epsilon found")

    # Plot the final memory-adjusted epsilon.
    if plot:
        plot_k_distance(d, min_samples, eps, OUT / "dbscan_k_distance.png")

    return eps, min_samples


def save_artifacts(model, P, name, extra=None):
    """Save the trained model and fitted preprocessing objects."""

    # Create the artifacts directory if it does not exist.
    artifacts = P["ROOT"] / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    # Save the model and preprocessing parameters to ensure
    # consistent feature transformations during future predictions.
    joblib.dump({
        "model": model,
        "scaler": P["scaler"],
        "encoder": P["encoder"],
        "num": P["num"],
        "cat": P["cat"],
        "adr_cap": P["cap"],

        # Include optional additional information.
        **(extra or {}),
    }, artifacts / f"{name}.joblib")

# ============================================================
# 7. BASELINE EXPERIMENT
# ============================================================

def main():

    # Load shared preprocessed training and validation data.
    P = load_preprocessing()
    X_train, X_val, OUT = P["X_train"], P["X_val"], P["OUT"]
    OUT.mkdir(parents=True, exist_ok=True)

    # Prevent data leakage from final booking outcomes.
    outcomes = {"IsCanceled", "ReservationStatus", "ReservationStatusDate"}
    if outcomes.intersection(P["features"]):
        raise ValueError("Remove booking outcomes from clustering features.")

    # 1. Select baseline hyperparameters using training data only.
    eps, min_samples = baseline_params(X_train, OUT)
    print(f"\nBaseline eps = {eps}, min_samples = {min_samples} "
          f"(see dbscan_k_distance.png)")

    # 2. Train DBSCAN on the entire training dataset.
    model, training_time = train_dbscan(X_train, eps, min_samples)

    # Stop if the configuration exceeds the memory restriction.
    if model is None:
        print("Baseline eps is too large for memory. Stopping.")
        return

    # 3. Obtain training labels and predict validation labels
    # using the nearest training core point without retraining.
    train_labels = model.labels_
    val_labels = predict_dbscan(model, X_val)

    # 4. Record model parameters and training information.
    results = {
        "Model": "DBSCAN",
        "Version": "Baseline",
        "Training_Samples": len(X_train),
        "Validation_Samples": len(X_val),
        "Number_of_Features": X_train.shape[1],
        "Epsilon": eps,
        "Min_Samples": min_samples,
        "Metric": "euclidean",
        "Core_Points": len(model.core_sample_indices_),
        "Training_Time_Seconds": training_time,
    }

    # Evaluate training and validation clustering performance.
    results.update(evaluate(X_train, train_labels, "Training"))
    results.update(evaluate(X_val, val_labels, "Validation"))

    print("\nDBSCAN Baseline Results")
    print(pd.Series(results).to_string())
    print("\nNote: Silhouette/DBI exclude noise points. Compare with K-Means/GMM "
          "using Silhouette_Noise_As_Cluster and Noise_pct.")

    # Warn about excessive clusters or noise using project-specific limits.
    if results["Training_Clusters"] > 10 or results["Training_Noise_pct"] > 20:
        print("Warning: too many clusters or too much noise - see the tuned model.")

    # Save baseline results for comparison with the tuned model.
    pd.DataFrame([results]).to_csv(OUT / "dbscan_baseline_results.csv", index=False)

    # 5. Analyze cluster sizes and distributions across datasets.
    save_distribution(train_labels, val_labels, "dbscan_baseline", OUT)

    # 6. Profile original training features using the same ADR cap
    # to preserve meaningful measurement units and consistent treatment.
    data = P["df"].loc[P["train"].index, P["features"]].copy()
    data["ADR"] = data["ADR"].clip(upper=P["cap"])
    save_profiles(data, train_labels, P["num"], P["cat"], "dbscan_baseline", OUT)

    # 7. Visualize validation clusters using training-fitted PCA.
    plot_pca(X_train, X_val, val_labels, "DBSCAN Baseline - Validation",
             OUT / "dbscan_baseline_pca.png")

    # 8. Save the trained model and preprocessing objects for future inference.
    save_artifacts(model, P, "dbscan_baseline")

    print("\nDBSCAN baseline completed successfully.")


# Run the baseline experiment only when this file is executed directly.
# Prevent automatic training when functions are imported by the tuned model.
if __name__ == "__main__":
    main()