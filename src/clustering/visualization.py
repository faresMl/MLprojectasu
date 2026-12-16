# Import plotting library
import matplotlib.pyplot as plt

# Import Principal Component Analysis
from sklearn.decomposition import PCA


# Reusable function to visualize clustering results
def plot_clusters(X_train, X_val, labels, title, path):

    # 1. Create PCA with two principal components
    pca = PCA(n_components=2, svd_solver="full")

    # 2. Learn principal components from training data
    pca.fit(X_train)

    # 3. Reduce validation data from 40 dimensions to 2
    points = pca.transform(X_val)

    # 4. Calculate explained variance percentages
    pc1, pc2 = pca.explained_variance_ratio_ * 100

    # 5. Create the figure and plotting area
    fig, ax = plt.subplots(figsize=(9, 6))

    # 6. Loop through the different clusters
    for k in sorted(set(labels)):

        # Select observations belonging to the current cluster
        group = points[labels == k]

        # Plot the selected observations
        ax.scatter(
            group[:, 0],
            group[:, 1],
            s=9,
            alpha=0.35,
            label=f"Cluster {k}"
        )

    # 7. Add axis labels
    ax.set_xlabel(f"PC1 ({pc1:.2f}%)")
    ax.set_ylabel(f"PC2 ({pc2:.2f}%)")

    # 8. Add title and legend
    ax.set_title(title)
    ax.legend()

    # 9. Adjust spacing and save the figure
    fig.tight_layout()
    fig.savefig(path, dpi=200)

    # 10. Release the figure from memory
    plt.close(fig)

    # 11. Display PCA results
    print("\nPCA Visualization Results")
    print("PC1 explained variance:", round(pc1, 2), "%")
    print("PC2 explained variance:", round(pc2, 2), "%")
    print("Total explained variance:", round(pc1 + pc2, 2), "%")