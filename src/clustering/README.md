# Task C — Booking segmentation (clustering)

Unsupervised: the outcome (`IsCanceled`, `ReservationStatus`) is never used as an input or to choose hyperparameters.

## Files
| File | Purpose |
|---|---|
| `feature_analysis.py` | Group-aware 70/15/15 split (`outputs/clustering/data_split.csv`), feature screening (variance, Spearman, Cramér's V, correlation ratio, IQR outliers, ADR ablation) → `selected_features.csv` |
| `preprocessing.py` | Removes bookings with zero or missing guests, adds TotalGuests and TotalNights, caps ADR at the training 99.9th percentile, StandardScaler for numeric features + one-hot for categorical features (fitted on training data only) |
| `visualization.py` | 2-D PCA scatter plot of clusters |
| `evaluation.py` | Unified evaluation of all 6 saved models (same protocol): Silhouette, Davies–Bouldin, Calinski–Harabasz, noise %, cluster sizes on validation and test; baseline vs tuned table; cluster interpretation; metric and PCA figures |
| `baseline/model_a.py`, `tuned/model_a_tuned.py` | **K-Means** — baseline k=3; grid k=2..10 × init {k-means++, random} × n_init {5, 10, 20} (54 configs) |
| `baseline/model_b.py`, `tuned/model_b_tuned.py` | **Gaussian Mixture** — grid k=2..8 × covariance {diag, spherical, tied, full} × reg_covar, plus seed-stability checks |
| `baseline/model_c.py`, `tuned/model_c_tuned.py` | **DBSCAN** — eps from k-distance knees/percentiles × min_samples; eligibility: 2–10 clusters, ≤20% noise, smallest cluster ≥2%. New bookings: nearest training core point within eps, else noise |

Selection uses validation Silhouette (primary) and Davies–Bouldin (secondary) with a minimum cluster-size rule.

## Run (from the project root)
```powershell
python -m src.clustering.feature_analysis
python -m src.clustering.baseline.model_a
python -m src.clustering.tuned.model_a_tuned
python -m src.clustering.baseline.model_b
python -m src.clustering.tuned.model_b_tuned
python -m src.clustering.baseline.model_c
python -m src.clustering.tuned.model_c_tuned --tune
python -m src.clustering.tuned.model_c_tuned --final
```
Outputs: `outputs/clustering/` · Models: `artifacts/{kmeans,gmm,dbscan}_{baseline,tuned}.joblib`
