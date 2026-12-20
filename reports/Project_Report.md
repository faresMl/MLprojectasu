# CSE382 — End-to-End Machine Learning Project
## City Hotel (H2) Booking Demand: Regression, Classification and Clustering

| | |
|---|---|
| Team | `<names — IDs — GitHub accounts>` |
| Repository | `<GitHub URL>` — submitted commit `<SHA>` |
| Dataset | H2.csv (City Hotel), 79,330 bookings × 31 source variables |
| Application | Streamlit GUI (`app/`) + command-line interface (`main.py`) |

All column names are the original H2 source labels (`IsCanceled`, `LeadTime`, `ADR`, …); no renaming is used.
Every number in this report is produced by the code in `src/` and stored in `outputs/`
(file names are given in each section so each result can be traced and regenerated).

---

## 1. Data understanding and preprocessing

**Sources:** `src/common/*`, `outputs/eda/` (`python main.py analyze`).

### 1.1 Overview

| Property | Value |
|---|---|
| Rows × columns | 79,330 × 31 (matches the published H2 description) |
| Arrival period | July 2015 – August 2017 |
| Exact duplicate rows | 25,902 (31,748 rows belong to a duplicate group) |
| Cancellation rate (`IsCanceled = 1`) | 41.73 % |
| ADR | mean 105.30, median 99.90, max 5,400, 1,208 rows with ADR = 0 |
| Missing values | `Company` 95.35 %, `Agent` ≈ 10 % (both stored as the text `NULL`), `Children` 4 rows |
| Unusual records | 167 bookings with zero guests, 2 bookings with ADR > 500 (one at 5,400) |

Figures: `missing_values.png`, `adr_distribution.png`, `numeric_distributions.png`,
`cancellation_rates.png`, `correlation_heatmap.png`; tables `column_summary.csv`,
`numeric_summary.csv` (includes skewness).

### 1.2 Findings that drove preprocessing

* **`NULL` is not a real category.** `Agent`/`Company` use the string `NULL`; the shared loader
  (`common_preprocessing.prepare_common_data`) converts it to a proper missing value. The raw file is never modified.
* **Strong skew.** `LeadTime`, stay lengths, `PreviousCancellations`, `BookingChanges`,
  `DaysInWaitingList` and ADR are right-skewed with long tails → tree models (scale-invariant) were preferred
  for the supervised tasks; for distance-based clustering the ADR tail is capped at the training 99.9th percentile.
* **Duplicates.** One third of the rows are exact duplicates. If duplicates fall in both training and
  test the test score is optimistic, so **every split is grouped**: regression groups exact duplicate records,
  classification groups identical input profiles (StratifiedGroupKFold) and clustering groups identical
  booking profiles (GroupShuffleSplit).
* **Outliers.** The single ADR = 5,400 booking is excluded from regression training only (documented,
  `EXCLUDED_ROW_INDEX = 8455`); the zero-guest bookings are excluded from clustering.

### 1.3 Pipelines

Each task builds a scikit-learn `Pipeline`/`ColumnTransformer`, so imputation, scaling and encoding are fitted on
the training data (or the training folds) only and applied identically at inference:

| Step | Regression | Classification | Clustering |
|---|---|---|---|
| Numeric | median impute + StandardScaler | median impute + StandardScaler | StandardScaler (ADR capped) |
| Categorical | "Unknown" impute + One-Hot (ignore unknown) | "missing" impute + One-Hot (categories with < 20 rows grouped, max 32) | One-Hot |
| Month | cyclical sin/cos | one-hot | one-hot |
| Engineered | — | — | `TotalGuests`, `TotalNights` |
| Split | 70/15/15, GroupShuffleSplit | 60/20/20, StratifiedGroupKFold (rate ≈ 41.7 %) | 70/15/15, GroupShuffleSplit |

---

## 2. Task A — ADR regression

**Sources:** `src/regression/`, `outputs/regression/`, `src/regression/outputs/ADR_Final/`.

### 2.1 Prediction point and features

ADR is predicted **when the reservation is created**. Inputs (19): `LeadTime`, `ArrivalDateYear`,
`ArrivalDateMonth` (cyclical), `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`,
`Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `Meal`,
`Country`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `Agent`, `CustomerType`
→ 390 columns after encoding. Excluded columns and reasons are listed in the leakage audit (§7).

### 2.2 Models and tuning

| | Model | Baseline | Search (GroupKFold on training split, metric RMSE) | Best configuration |
|---|---|---|---|---|
| A | Decision Tree | defaults | Grid: max_depth {5,10,15,20,30,None} × min_samples_split {2,5,10,20} × min_samples_leaf {1,2,5,10} × max_features {None,0.5,sqrt}, 5 folds | min_samples_leaf 5, min_samples_split 20 |
| B | Random Forest | 100 trees | Randomized (30 iters, 6 params, 5 folds) then focused grid n_estimators {100,150,200}, 3 folds | 200 trees, max_features 1.0 |
| C | XGBoost, Tweedie (power 1.5) | defaults | Focused grid then extended grid: n_estimators {300,500,700} × learning_rate {0.1,0.2} × max_depth {6,8} | 500 trees, lr 0.2, depth 6 |

The Tweedie objective was chosen because the squared-error XGBoost produced negative ADR predictions
(270 on training, 46 on validation; Tweedie: 0 — `ADR_Final/Experiments/XGBoost_Tweedie`).

### 2.3 Results (`outputs/regression/ADR_Evaluation_Summary.csv`)

| Model | Config | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| **C XGBoost** | **Tuned** | 9.52 | **16.02** | **0.838** | 9.43 | 15.99 | 0.832 |
| B Random Forest | Tuned | 8.77 | 16.67 | 0.825 | 8.53 | 16.02 | 0.831 |
| B Random Forest | Baseline | 8.91 | 16.80 | 0.822 | 8.59 | 16.03 | 0.831 |
| C XGBoost | Baseline | 11.00 | 18.66 | 0.780 | 10.43 | 16.95 | 0.811 |
| A Decision Tree | Tuned | 11.95 | 21.41 | 0.711 | 11.20 | 20.22 | 0.731 |
| A Decision Tree | Baseline | 10.58 | 22.30 | 0.686 | 10.32 | 21.28 | 0.702 |

Tuning lowered validation RMSE for every model: XGBoost −14.1 %, Decision Tree −4.0 %, Random Forest −0.8 %
(`ADR_Baseline_vs_Tuned.csv`).

**Selection:** lowest validation RMSE → **XGBoost (Tweedie) tuned, without PCA**. The test split was evaluated
once after the choice was frozen; test RMSE (15.99) is close to validation (16.02), so the model generalises.
Random Forest has the lowest MAE but larger squared errors on expensive bookings and a much larger
train/validation gap (overfitting); XGBoost has the best RMSE and R² with a smaller gap.

Figures: `ADR_Validation_Metrics.png`, `ADR_Selected_Actual_vs_Predicted.png`, `ADR_Selected_Residuals.png`.
Errors grow with ADR (heteroscedastic residuals): very expensive and zero-ADR (complimentary) bookings are the
hardest cases (`ADR_Final/Tolerance_Analysis`).

---

## 3. Task B — IsCanceled classification

**Sources:** `src/classification/`, `outputs/classification/`.

### 3.1 Prediction point and features

Prediction is made **immediately after the reservation is created**. Inputs (21): `LeadTime`, arrival date
fields (year, week, day, month), stay lengths, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`,
`PreviousCancellations`, `PreviousBookingsNotCanceled`, `ADR`, `Meal`, `Country`, `MarketSegment`,
`DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent` (116 columns after encoding).
`ADR` and `DepositType` are marked *provisional* (see §7).

Split: StratifiedGroupKFold 60/20/20 → 47,634 / 15,847 / 15,849 rows, cancellation rate 41.7 % in every split.
CV: 3-fold stratified group folds on the training split; tuning metric **F1** (the positive class is the business risk and
the classes are imbalanced, so accuracy alone is misleading).

### 3.2 Models and tuning

| | Model | Search space (GridSearchCV) | Best |
|---|---|---|---|
| A | Logistic Regression | C {0.1, 1, 10} × class_weight {None, balanced} | C 0.1, balanced |
| B | Decision Tree | max_depth {6, 14, None} × min_samples_leaf {1, 10, 30} | None, 30 |
| C | Random Forest | n_estimators {100, 200} × max_depth {12, None} × min_samples_leaf {1, 5} | 200, None, 1 |

### 3.3 Results (`outputs/classification/classification_model_comparison.csv`, validation split)

| Model | Variant | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **C Random Forest** | **Tuned** | 0.749 | 0.813 | 0.826 | 0.699 | **0.758** | **0.901** | 0.884 | 68.7 |
| C Random Forest | Baseline | 0.748 | 0.813 | 0.825 | 0.700 | 0.757 | 0.901 | 0.883 | 12.9 |
| B Decision Tree | Tuned | 0.733 | 0.778 | 0.777 | 0.658 | 0.712 | 0.876 | 0.856 | 11.8 |
| A Logistic | Tuned | 0.718 | 0.766 | 0.736 | 0.685 | 0.710 | 0.852 | 0.832 | 10.3 |
| B Decision Tree | Baseline | 0.720 | 0.761 | 0.723 | 0.694 | 0.708 | 0.753 | 0.632 | 4.3 |
| A Logistic | Baseline | 0.690 | 0.764 | 0.791 | 0.591 | 0.677 | 0.849 | 0.832 | 4.7 |

Tuning helped most where the baseline was poorly regularised: the unpruned tree's ROC-AUC rose from 0.753 to 0.876
(`min_samples_leaf = 30` gives calibrated leaf probabilities); class balancing raised Logistic recall from
0.59 to 0.69.

**Selection:** highest validation F1, tie-break ROC-AUC → **Random Forest tuned**.
**Final test (evaluated once):** accuracy 0.814, precision 0.821, recall 0.708, **F1 0.760, ROC-AUC 0.911**,
PR-AUC 0.895; confusion matrix TN 8,215 · FP 1,022 · FN 1,933 · TP 4,679
(`tuned/random_forest_test_metrics.json`, `random_forest_final_test_*.png`).
The GUI exposes the decision threshold, so recall can be traded for precision if missed cancellations are costlier.

---

## 4. PCA and LDA

**Sources:** `src/dimensionality/`, `outputs/dimensionality/`, `src/regression/outputs/ADR_Final/PCA/`.
All transforms are steps inside the model pipeline, fitted on the training split only.

**Regression (390 encoded features).** 90 / 95 / 99 % variance needs 18 / 28 / 80 components.

| Model | Without PCA (390) | PCA 28 (95 %) | PCA 80 (99 %) |
|---|---:|---:|---:|
| XGBoost tuned — val RMSE | **16.02** | 25.10 | 20.49 |
| Random Forest tuned — val RMSE | **16.67** | 20.75 | 19.20 |

**Classification (116 encoded features).** 34 components keep 95 % of the variance.

| Model | Original (116) | PCA (34) | LDA (1) |
|---|---:|---:|---:|
| Logistic Regression — val F1 | 0.677 | 0.651 | **0.680** |
| Decision Tree — val F1 | **0.708** | 0.677 | — |

**Interpretation.** PCA hurt every supervised model: it is unsupervised, so it keeps the directions of largest
*input* variance, while the signal for ADR/cancellation sits in specific one-hot columns (room type, segment,
deposit) that carry little variance; trees also lose their axis-aligned splits. LDA (one component for a binary
target) is supervised and matches the original Logistic Regression (F1 0.680 vs 0.677) with 1 dimension instead
of 116. Deployed models therefore use the original features.

---

## 5. Task C — Clustering

**Sources:** `src/clustering/`, `outputs/clustering/` (`python main.py evaluate --task clustering`).

### 5.1 Features and preprocessing

Features chosen from the feature analysis (`feature_analysis.csv`, association tables): `ADR`, `LeadTime`,
`PreviousCancellations`, `TotalOfSpecialRequests`, `TotalGuests`, `TotalNights` (numeric) and `MarketSegment`,
`ArrivalDateMonth`, `CustomerType`, `DepositType`, `Meal`, `ReservedRoomType` (categorical) → 43 columns.
They describe *who books, when, how and for how much*. ADR is capped at the training 99.9th percentile (290);
numeric columns are standardised because all three algorithms use Euclidean distances.
Split 70/15/15: hyperparameters are chosen on validation, test is only for confirmation.

### 5.2 Algorithms and optimisation (unsupervised criteria only)

| Algorithm | Baseline | Search | Selection rule | Chosen |
|---|---|---|---|---|
| K-Means (full training data) | k = 3, n_init 10 | k 2–10 × init {k-means++, random} × n_init {5,10,20} (54 configs), elbow plot | validation Silhouette, then DBI, smallest cluster ≥ 2 % | k = 6, n_init 20 |
| GMM | k = 3, diag | k 2–8 × covariance {full, diag, tied, spherical} × reg_covar {1e-6, 1e-3}, then seed/stability checks | validation Silhouette, then DBI, smallest cluster ≥ 2 % (AIC/BIC recorded) | k = 3, spherical |
| DBSCAN | k-distance knee, min_samples = 2 × features | min_samples {10…250} × eps from k-distance percentiles {50…95} | Silhouette (noise as a group), DBI, noise % | eps 1.99, min_samples 125 |

DBSCAN has no `predict`; new bookings take the label of the nearest core point within eps, otherwise noise.

### 5.3 Results (`clustering_evaluation_summary.csv`, same protocol for all six models)

| Algorithm | Version | Clusters | Val Silhouette ↑ | Val DBI ↓ | Val Calinski-Harabasz ↑ | Test Silhouette | Test DBI |
|---|---|---:|---:|---:|---:|---:|---:|
| K-Means | Baseline | 3 | 0.139 | 2.112 | 1774 | 0.140 | 2.123 |
| K-Means | Tuned | 6 | 0.142 | 1.850 | 1418 | 0.132 | 1.817 |
| GMM | Baseline | 3 | 0.072 | 3.037 | 638 | 0.068 | 3.115 |
| GMM | Tuned | 3 | 0.145 | 2.171 | 1558 | 0.139 | 2.298 |
| DBSCAN | Baseline | 2 | 0.238 | 1.411 | 1295 | 0.213 | 1.420 |
| DBSCAN | Tuned | 2 | 0.241 | 1.298 | 1030 | 0.226 | 1.274 |

Optimisation improved every algorithm (GMM Silhouette doubled, every DBI decreased). Silhouette values are low
overall (≈ 0.14–0.24): booking data forms overlapping groups rather than well-separated blobs. DBSCAN's higher
score is partly because it isolates 6.8 % of bookings as noise and finds only one large dense cluster, so
**K-Means (k = 6) gives the most useful segmentation** for interpretation.

### 5.4 Interpretation of the K-Means segments (validation split)

| Cluster | Share | Profile | Cancel rate* |
|---|---:|---|---:|
| 0 | 11.6 % | Families / high price: ADR 171, 3.1 guests, Online TA | 40 % |
| 1 | 14.7 % | Very early group bookings: lead time 277 days, Groups, often Non-Refund deposit | 76 % |
| 2 | 24.5 % | Engaged online guests: 1.5 special requests, short lead time, Online TA | 22 % |
| 3 | 32.4 % | Short-notice standard bookings: lead time 53, ADR 92, mixed segments | 34 % |
| 4 | 8.3 % | Risky groups: previous cancellations ≈ 1.1, lead time 230, Non-Refund deposit | 93 % |
| 5 | 8.5 % | Long stays: 6.7 nights, Online TA | 39 % |

\*The cancellation rate is computed **after** clustering, for interpretation only; `IsCanceled` was never an
input nor used to choose any hyperparameter. GMM and DBSCAN find the same "early group / Non-Refund" segment
(GMM cluster 0, DBSCAN cluster 1), which confirms it is a real structure in the data.

Visualisations: `clustering_tuned_test_pca.png`, `*_pca.png`, `kmeans_elbow.png`, `gmm_metrics_by_k.png`,
`dbscan_k_distance*.png`. No agglomerative clustering was selected, so no dendrogram is required.

---

## 6. Model comparison and selection

| Task | Families compared | Criterion | Deployed model | Artifact |
|---|---|---|---|---|
| Regression | Decision Tree, Random Forest, XGBoost × baseline/tuned × ±PCA | lowest validation RMSE | XGBoost Tweedie, tuned | `artifacts/regression/ADR_xgboost_Tuned_Pipeline.joblib` |
| Classification | Logistic, Decision Tree, Random Forest × baseline/tuned; original/PCA/LDA | highest validation F1 (tie: ROC-AUC) | Random Forest, tuned | `artifacts/classification/random_forest_tuned.joblib` |
| Clustering | K-Means, GMM, DBSCAN × baseline/tuned | Silhouette, DBI, cluster size, interpretability | K-Means k = 6 | `artifacts/kmeans_tuned.joblib` |

The protocol was identical inside each task (same split, same folds, same metric), training times are recorded
in every results table, and the test split was used once per supervised task after selection.

---

## 7. Leakage audit

### 7.1 Regression (ADR at reservation creation)

| Column | Risk | Decision |
|---|---|---|
| `IsCanceled`, `ReservationStatus`, `ReservationStatusDate` | Outcome of the booking, known only at the end; cancelled bookings may also be priced differently | **Excluded** |
| `AssignedRoomType` | Decided at check-in, often an upgrade *because of* price — indirect target information | **Excluded** |
| `BookingChanges`, `DaysInWaitingList` | Accumulate after creation; changes can be price changes | **Excluded** |
| `TotalOfSpecialRequests`, `RequiredCarParkingSpaces` | May be added later | **Excluded** (conservative) |
| `DepositType` | Deposit terms may be set together with or after the final price | **Excluded** (conservative) |
| `Company` | 95 % missing | Excluded |
| `ArrivalDateWeekNumber` | Redundant with month/day | Excluded |
| `LeadTime`, arrival date, stay lengths, party size, meal, channel, segment, reserved room, agent, customer type | Fixed when the reservation is entered | **Used** |

### 7.2 Classification (IsCanceled right after creation)

| Column | Risk | Decision |
|---|---|---|
| `ReservationStatus` | Equals the target ("Canceled"/"No-Show"/"Check-Out") — direct leakage | **Excluded** |
| `ReservationStatusDate` | For cancelled bookings it is the cancellation date (before arrival) — indirect leakage | **Excluded** |
| `AssignedRoomType` | Set at check-in: it differs from the reserved type for 14.7 % of kept bookings but only 1.3 % of cancelled ones — reveals the outcome | **Excluded** |
| `BookingChanges`, `DaysInWaitingList`, `TotalOfSpecialRequests`, `RequiredCarParkingSpaces` | Values grow while the booking stays alive; `RequiredCarParkingSpaces` is 0 for every cancelled booking in H2 | **Excluded** |
| `CustomerType` | May be re-labelled later (e.g. Transient-Party / Group) | **Excluded** (conservative) |
| `Company` | 95 % missing | Excluded |
| `DepositType` | Known at booking, but 99.8 % of "Non Refund" bookings are cancelled in H2 (12,868 rows) — a strong, possibly artefactual signal | **Kept, flagged provisional** |
| `ADR` | Rate is quoted at booking but could be revised later | **Kept, flagged provisional** |

### 7.3 Clustering

* Outcome fields (`IsCanceled`, `ReservationStatus`, `ReservationStatusDate`) are never inputs: otherwise the
  "segments" would simply rediscover cancelled vs. kept bookings.
* Post-booking fields (`AssignedRoomType`, `BookingChanges`, waiting list) are not used.
* Hyperparameters are selected with Silhouette / DBI / BIC on the validation split only — the target is used only
  afterwards to describe the clusters (§5.4).

### 7.4 Separation of the workflow

1. **Split first.** Every task splits by *groups* (identical records / identical booking profiles), so
   duplicates cannot leak between train/validation/test. The split indices are saved and re-verified (`ADR_Final_Split_Indices.csv`,
   `split_rows.csv`, `data_split.csv`).
2. **Fit on training data only.** Imputers, scalers, encoders, ADR cap, PCA and LDA are steps inside a
   `Pipeline`; during CV they are re-fitted inside each fold.
3. **Tune on training folds / validation.** GridSearch/RandomizedSearch use GroupKFold on the training split;
   clustering uses the validation split.
4. **Test once.** The test split is evaluated only after the model choice is frozen; the ADR scripts refuse to
   overwrite saved test results, and the classification test is behind an explicit `--eval-test` flag.
5. **Inference** loads the saved fitted pipelines; nothing is re-fitted on new bookings.

---

## 8. Application

* **GUI:** `python -m streamlit run app/streamlit_app.py` (or `run_app.bat`). Pages: home (dataset, data quality,
  EDA, leakage policy, artifact status), Regression, Classification, Clustering, PCA/LDA, Model Comparison.
  Users can enter a booking or load a random held-out test booking and compare the prediction with the true
  value, view all metrics, tuning grids and figures, and run every training/tuning script from buttons.
* **CLI:** `python main.py analyze | train | tune | evaluate | cluster | reduce | predict | app | test`.
* **Artifacts:** saved fitted pipelines in `artifacts/`; inference never retrains.

## 9. Reproducibility

Fixed seed 42 everywhere; pinned versions in `requirements.txt`; exact commands in `README.md`;
`python main.py test` runs the smoke tests (data shape, leakage feature lists, saved models load and predict).

## 10. Limitations and future work

* Only tree/linear families were compared; KNN, SVM/SVR and MLP models could be added.
* Clustering separation is weak (Silhouette < 0.25); Gower distance or k-prototypes may suit the mixed data better.
* `DepositType` and `ADR` in the classifier should be confirmed with the hotel's booking process.

## 11. Team contributions

| Member | GitHub | Main contributions |
|---|---|---|
| `<name>` | `<account>` | `<e.g. data audit, common preprocessing>` |
| `<name>` | `<account>` | `<e.g. ADR regression>` |
| `<name>` | `<account>` | `<e.g. classification, PCA/LDA>` |
| `<name>` | `<account>` | `<e.g. clustering>` |
| `<name>` | `<account>` | `<e.g. GUI, integration>` |

## Reference

N. António, A. de Almeida, L. Nunes, "Hotel booking demand datasets", *Data in Brief* 22 (2019) 41–49.
