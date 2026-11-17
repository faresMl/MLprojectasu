# Clustering evaluation and K-Means review corrections

These are ordinary Python project files designed to be copied into the existing
`MLprojectasu` repository. They do **not** replace or modify the existing EDA,
preprocessing, baseline, k-search, or sensitivity scripts.

## What was corrected

1. `clustering_evaluation.py`: shared score functions, exact chunked Silhouette,
   same-row ARI checks, and fixed evaluation-cohort metadata.
2. `prepare_clustering_cohorts.py`: freeze and hash 10,000-row common training
   cohort, unique transformed training profiles, and 2,000 validation sample.
3. `clustering_kmeans_review.py`: document selection criteria **before the new
   init/n_init search**, compare `k = 4, 6, 8` with `init = {k-means++, random}`
   and `n_init = {1,10,20}`; calculate seed stability on identical validation
   rows, save the selected K-Means-only candidate and linked `cluster_names.json`.
4. Calculate exact Silhouette on the **full 12,068-row validation set** for
   original `k=3` and selected `k=6`, plus the frozen 10,000-row training cohort.
   Full Silhouette is computed in distance batches to control memory.
5. Generate `kmeans_baseline_vs_tuned.csv`, with all metrics labeled as
   selection-set or training-cohort results. The test partition is never used.
6. When an earlier 30/70 model is available, evaluate its labels on all
   validation rows in the same original 50/50 geometry for fair comparison.
7. Automated tests confirm Silhouette agrees with scikit-learn, including
   duplicated records and singleton clusters.

**Critical honesty rule:** The original k-search and weighting experiments
occurred before this documented additional selection criterion. Do not claim
that our earlier decisions were preregistered. This new protocol is frozen
**only before the additional init/n_init experiments**.

## Before running

Existing project inputs:

- `outputs/clustering_preprocessing/core_7features_50_50.npz`
- `outputs/clustering_kmeans/k_search/models/kmeans_k3.joblib`
- `outputs/clustering_kmeans/k_search/models/kmeans_k6.joblib`
- `clustering_preprocessing.py` (already used to produce matrices)

Use the same virtual environment that generated the original models.
Required libraries: numpy, pandas, scipy, scikit-learn, joblib.

## PowerShell commands from your project root

Copy all Python files to the root, and the two tests into your `tests/` folder.

```powershell
python -m py_compile clustering_evaluation.py prepare_clustering_cohorts.py clustering_kmeans_review.py
python -m unittest discover -s tests -v
python prepare_clustering_cohorts.py
python clustering_kmeans_review.py --stage tune
python clustering_kmeans_review.py --stage evaluate
```

The frozen cohort command is safe to rerun: it compares hashes and refuses to
silently replace the saved cohort if the underlying matrices changed.

**No need to redo existing EDA or preprocessing**. **Do not run GMM or final
TEST evaluation at this step**.

## New output locations

`outputs/clustering_evaluation/`:

- `frozen_cohorts.npz`, `cohort_protocol.json`
- `common_train_10000.csv`, `unique_train_profiles.csv`
- `validation_rows.csv`, `validation_silhouette_2000.csv`

`outputs/clustering_kmeans/review_fixes/`:

- `model_selection_protocol.json` (documented extra-search rule)
- `kmeans_init_ninit_search.csv` (all 18 configurations)
- `best_config.json`, `kmeans_k6_tuned.joblib`, `cluster_names.json`
- `kmeans_baseline_vs_tuned.csv`, `full_silhouette_results.json`
- `representation_full_validation.csv` (only if prior 30/70 model is present)

## Numbers reproduced from the available H2 project artifacts

| Result | k=3 baseline | k=6 preferred |
|---|---:|---:|
| Earlier 2,000-validation silhouette | 0.2334 | 0.3499 |
| **Exact all-12,068-validation silhouette** | **0.234234** | **0.339620** |
| Exact 10,000-train-cohort silhouette | 0.236601 | 0.331463 |
| Full validation Davies–Bouldin | 1.746292 | 1.374329 |
| Full train inertia | 19,701.515 | 13,094.305 |

Under the new `k=6` grid with fixed reference sample and thresholds (mean seed
ARI >= 0.95, smallest validation cluster >= 2.5%), the best eligible setting
remains **`k-means++`, `n_init=10`, `random_state=42`**. A `n_init=1` candidate
has high sampled silhouette but fails the seed-stability threshold.

Full validation on identical original 50/50 geometry also gave:

- 50/50 model labels: **0.339620**
- 30/70 model labels: **0.350457**

This comparison does **not** establish whether the gap is sampling noise; a
confidence analysis has not been run. Retaining 50/50 is a deliberate
interpretability trade-off (a clearer short-notice segment), not a claim that
it maximizes full-validation silhouette.

## Other review items still open

Recommended extras: bootstrap training-resample stability, identical lead-time
capping for the Groups drift check, version-pinned project dependencies,
repository/commit provenance, final dedicated leakage-audit chapter, agreed
ownership of PCA, and final cross-algorithm comparison, app, and held-out test.

The shared 10,000-row cohort can be used later to refit **each** algorithm for
apples-to-apples transductive comparison. Evaluating a model fitted on 55,548
rows using those same 10,000 observations does not by itself establish a fair
training-cohort comparison against Agglomerative.
