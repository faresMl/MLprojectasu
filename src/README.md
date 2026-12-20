# Source code

| Package | Task | Entry points (run from the project root) |
|---|---|---|
| `common/` | Shared loading, data audit, validation, saved EDA | `python -m src.common.final_validation`, `python -m src.common.eda` |
| `regression/` | Task A — ADR regression (Decision Tree, Random Forest, XGBoost) | `python -m src.regression.baseline.models`, `tuned.models_tuned`, `evaluation` (see `regression/README.md`) |
| `classification/` | Task B — IsCanceled classification (Logistic, Decision Tree, Random Forest) | `python -m src.classification.baseline.model_a` … `tuned.model_c_tuned` |
| `clustering/` | Task C — booking segmentation (K-Means, GMM, DBSCAN) | `python -m src.clustering.baseline.model_a` … `tuned.model_c_tuned`, `evaluation` |
| `dimensionality/` | PCA and LDA experiments | `python -m src.dimensionality.pca`, `python -m src.dimensionality.lda` |

Every module uses a fixed seed (42), fits preprocessing on training data only, and saves
models to `artifacts/` and tables/figures to `outputs/`.
