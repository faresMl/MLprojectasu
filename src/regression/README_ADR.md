# ADR Regression – H2 City Hotel Booking Demand

## 1. Project Overview

This module addresses the Average Daily Rate (ADR) prediction task
within the CSE382 Introduction to Machine Learning project.

The objective is to develop a supervised regression system capable
of estimating the average daily room rate of a hotel reservation
using information available at reservation creation, before price
finalization.

Three regression algorithms are implemented and evaluated:

- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

The experimental workflow includes data preparation, leakage
prevention, baseline training, outlier investigation, hyperparameter
optimization, dimensionality reduction, model selection, and
held-out test evaluation.

## 2. Dataset

Dataset: H2 City Hotel Booking Demand

Input file:

`data/raw/H2.csv`

Dataset characteristics:

- Original observations: 79,330
- Original columns: 31
- Target variable: ADR
- Selected input features: 19
- Processed input features: 390
- Random seed: 42

The original dataset is preserved without modification.

## 3. Feature Selection and Leakage Prevention

Only features considered appropriate for the intended prediction
point are included in the regression pipeline.

### Selected Features

| Feature | Representation |
|---|---|
| LeadTime | Numerical |
| ArrivalDateYear | Numerical |
| ArrivalDateMonth | Cyclical |
| ArrivalDateDayOfMonth | Numerical |
| StaysInWeekendNights | Numerical |
| StaysInWeekNights | Numerical |
| Adults | Numerical |
| Children | Numerical |
| Babies | Numerical |
| Meal | Categorical |
| Country | Categorical |
| MarketSegment | Categorical |
| DistributionChannel | Categorical |
| IsRepeatedGuest | Binary |
| PreviousCancellations | Numerical |
| PreviousBookingsNotCanceled | Numerical |
| ReservedRoomType | Categorical |
| Agent | Categorical |
| CustomerType | Categorical |

### Excluded Features

| Feature | Reason for Exclusion |
|---|---|
| IsCanceled | Reservation outcome information |
| ArrivalDateWeekNumber | Redundant arrival-date information |
| AssignedRoomType | Potential post-reservation information |
| BookingChanges | Post-reservation modifications |
| DepositType | Uncertain availability before price finalization |
| Company | Approximately 95.35% missing values |
| DaysInWaitingList | Potential post-reservation information |
| RequiredCarParkingSpaces | Uncertain availability at prediction time |
| TotalOfSpecialRequests | Potentially updated after reservation creation |
| ReservationStatus | Reservation outcome information |
| ReservationStatusDate | Post-reservation outcome information |

Feature exclusion follows a conservative leakage-prevention policy.
Not every excluded feature is necessarily a confirmed leakage source.

## 4. Data Splitting

Exact duplicate records are retained because the dataset does not
contain a reliable unique reservation identifier.

However, identical records are assigned to the same group to
prevent them from appearing across different data partitions.

GroupShuffleSplit is used to create approximately:

- 70% training data
- 15% validation data
- 15% testing data

| Partition | Original Rows | Final Rows |
|---|---:|---:|
| Training | 55,424 | 55,423 |
| Validation | 11,934 | 11,934 |
| Testing | 11,972 | 11,972 |
| Total | 79,330 | 79,329 |

The difference of one observation results from the documented
training-only extreme-outlier exclusion.

No validation or test observations are removed.

## 5. Data Preprocessing

A reusable scikit-learn ColumnTransformer is implemented in:

`adr_preprocessing.py`

### Numerical Features

- Median imputation.
- StandardScaler normalization.

### Categorical Features

- Missing-value replacement using the Unknown category.
- Removal of unnecessary surrounding whitespace.
- One-hot encoding.
- Handling unseen categories using handle_unknown="ignore".

### Binary Features

- Direct passthrough of IsRepeatedGuest.

### Cyclical Features

ArrivalDateMonth is represented using sine and cosine
transformations to preserve the cyclical relationship between
months, including December and January.

### Final Feature Representation

| Feature Group | Dimensions |
|---|---:|
| Numerical | 10 |
| Binary | 1 |
| One-hot encoded categorical | 377 |
| Cyclical | 2 |
| Total | 390 |

All fitted preprocessing operations are learned exclusively from
the training partition.

During cross-validation, preprocessing is refitted independently
within each training fold to prevent information leakage.

Dense numerical representations are used consistently across
the regression experiments.

## 6. Extreme-Outlier Investigation

The initial baseline experiments revealed unusually large
prediction errors, particularly for the Decision Tree and
Random Forest models.

Further investigation identified a training observation with:

- Original row index: 8455
- ADR value: 5400

This observation was substantially larger than the remaining
training target values.

Decision Tree leaf analysis demonstrated that this observation
formed a single-sample terminal leaf that also received a
validation observation with an actual ADR of 65.

A controlled experiment was conducted by excluding only the
extreme training observation while retaining the original
preprocessing representation and validation partition.

### Controlled Experiment Results

| Model | Original Validation RMSE | RMSE Without Extreme Row |
|---|---:|---:|
| Decision Tree | 53.3750 | 22.2243 |
| Random Forest | 31.1701 | 16.7946 |
| XGBoost | 21.8967 | 17.9647 |

The XGBoost model in this historical experiment used the
squared-error objective.

Based on these findings, the final training policy excludes
only row 8455.

The observation is treated as an extreme and influential
observation, rather than a confirmed data-entry error.

The final preprocessing pipeline is subsequently refitted
using the retained training observations.

No additional outlier removal, target clipping, or prediction
clipping is applied.

## 7. XGBoost Objective Selection

The initial XGBoost model used:

`objective="reg:squarederror"`

Although ADR is non-negative, this objective does not constrain
the model to produce non-negative predictions.

The squared-error model produced 46 negative validation
predictions, predominantly for reservations with zero ADR.

An additional experiment investigated whether removing numerical
feature scaling resolved this issue. Removing StandardScaler
did not resolve the negative-prediction problem.

The Tweedie regression objective was subsequently evaluated:

- Objective: reg:tweedie
- Tweedie variance power: 1.5

### Objective Comparison

| Metric | Squared Error | Tweedie |
|---|---:|---:|
| Validation MAE | 10.6855 | 10.9989 |
| Validation RMSE | 17.9647 | 18.6592 |
| Validation R2 | 0.7962 | 0.7801 |
| Negative validation predictions | 46 | 0 |

The Tweedie objective was selected because it provides
non-negative predictions without post-processing or clipping.

This decision initially introduced a modest deterioration in
aggregate validation metrics, which was subsequently addressed
through hyperparameter optimization.

Tweedie predictions are generally strictly positive and may
approach zero without predicting exact zero values.

Historical experimental outputs are retained. However, the
original temporary objective-investigation script is no longer
part of the maintained execution workflow.

## 8. Official Baseline Models

The final baseline models are trained after applying the
approved training-data policy and refitting preprocessing.

### Decision Tree

- Criterion: squared_error
- Maximum depth: None
- Minimum samples split: 2
- Minimum samples leaf: 1
- Random state: 42

### Random Forest

- Number of estimators: 100
- Criterion: squared_error
- Maximum depth: None
- Minimum samples split: 2
- Minimum samples leaf: 1
- Maximum features: 1.0
- Bootstrap: True
- Random state: 42

### XGBoost

- Objective: reg:tweedie
- Tweedie variance power: 1.5
- Effective number of estimators: 100
- Effective learning rate: 0.3
- Effective maximum depth: 6
- Random state: 42

### Baseline Validation Results

| Model | MAE | MSE | RMSE | R2 |
|---|---:|---:|---:|---:|
| Decision Tree | 10.5847 | 497.3208 | 22.3007 | 0.6859 |
| Random Forest | 8.9057 | 282.3917 | 16.8045 | 0.8217 |
| XGBoost | 10.9989 | 348.1650 | 18.6592 | 0.7801 |

Random Forest achieves the strongest baseline validation
performance.

Decision Tree exhibits substantial overfitting, while XGBoost
has the smallest baseline training-validation R2 gap.

All official baseline models produce zero negative validation
predictions.

## 9. Hyperparameter Optimization

Hyperparameter optimization is conducted using group-aware
cross-validation on the final training partition.

The primary optimization metric is Root Mean Squared Error
(RMSE), implemented through the scikit-learn scoring function:

`neg_root_mean_squared_error`

RMSE is selected because it penalizes large pricing errors more
strongly than MAE.

This reflects a modeling preference for reducing large errors,
rather than an empirically established hotel business cost.

The held-out test partition is not used during optimization.

### 9.1 Decision Tree

Optimization method: GridSearchCV

Cross-validation: 5-fold GroupKFold

Search space:

| Hyperparameter | Candidate Values |
|---|---|
| max_depth | 5, 10, 15, 20, 30, None |
| min_samples_split | 2, 5, 10, 20 |
| min_samples_leaf | 1, 2, 5, 10 |
| max_features | None, 0.5, sqrt |

- Candidate configurations: 288
- Cross-validation fits: 1,440

Selected configuration:

- max_depth: None
- min_samples_split: 20
- min_samples_leaf: 5
- max_features: None

| Metric | Baseline | Tuned |
|---|---:|---:|
| Mean CV RMSE | 22.3432 | 19.5549 |
| Validation MAE | 10.5847 | 11.9526 |
| Validation RMSE | 22.3007 | 21.4074 |
| Validation R2 | 0.6859 | 0.7106 |

The selected configuration reduces RMSE and the
training-validation generalization gap.

However, validation MAE increases.

An additional exploratory pruning experiment did not improve
external validation performance and was not retained in the
final model configuration.

### 9.2 Random Forest

#### Initial Randomized Search

Optimization method: RandomizedSearchCV

Cross-validation: 5-fold GroupKFold

Search space:

| Hyperparameter | Candidate Values |
|---|---|
| n_estimators | 50, 100, 200, 300 |
| max_depth | 10, 15, 20, 30, None |
| min_samples_split | 2, 5, 10, 20 |
| min_samples_leaf | 1, 2, 5, 10 |
| max_features | 1.0, 0.7, 0.5, sqrt |
| max_samples | None, 0.7, 0.9 |

- Sampled configurations: 30
- Cross-validation fits: 150

The best initial configuration improved mean cross-validation
RMSE but performed worse than the baseline on the external
validation partition.

#### Focused Grid Search

A subsequent exploratory focused search investigates the number
of trees while preserving the baseline tree configuration.

Optimization method: GridSearchCV

Cross-validation: 3-fold GroupKFold

Search space:

- n_estimators: 100, 150, 200

Selected configuration:

- n_estimators: 200
- max_depth: None
- min_samples_split: 2
- min_samples_leaf: 1
- max_features: 1.0
- bootstrap: True
- random_state: 42

| Metric | Baseline | Focused Tuned |
|---|---:|---:|
| Mean 3-fold CV RMSE | 17.6975 | 17.6361 |
| Validation MAE | 8.9057 | 8.7655 |
| Validation RMSE | 16.8045 | 16.6694 |
| Validation R2 | 0.8217 | 0.8245 |

The focused configuration is retained as the final tuned
Random Forest model.

The 3-fold and 5-fold cross-validation scores are not treated
as directly comparable estimates.

### 9.3 XGBoost

The Tweedie objective and variance power are retained
throughout the official tuning experiments.

#### Initial Focused Grid Search

Optimization method: GridSearchCV

Cross-validation: 3-fold GroupKFold

| Hyperparameter | Candidate Values |
|---|---|
| n_estimators | 100, 200, 300 |
| learning_rate | 0.1, 0.3 |
| max_depth | 4, 6 |

- Candidate configurations: 12
- Cross-validation fits: 36

Selected configuration:

- n_estimators: 300
- learning_rate: 0.1
- max_depth: 6

#### Extended Focused Grid Search

| Hyperparameter | Candidate Values |
|---|---|
| n_estimators | 300, 500, 700 |
| learning_rate | 0.1, 0.2 |
| max_depth | 6, 8 |

- Candidate configurations: 12
- Cross-validation fits: 36

Final selected configuration:

- n_estimators: 500
- learning_rate: 0.2
- max_depth: 6
- objective: reg:tweedie
- tweedie_variance_power: 1.5
- random_state: 42

### XGBoost Three-Stage Comparison

| Metric | Baseline | Focused | Extended |
|---|---:|---:|---:|
| Mean 3-fold CV RMSE | 17.0086 | 16.8194 | 16.3426 |
| Validation MAE | 10.9989 | 10.7547 | 9.5180 |
| Validation RMSE | 18.6592 | 18.1589 | 16.0239 |
| Validation R2 | 0.7801 | 0.7917 | 0.8378 |
| Negative validation predictions | 0 | 0 | 0 |

The extended configuration is retained as the final tuned
XGBoost model.

## 10. Principal Component Analysis

PCA is investigated as an alternative feature representation
for the tuned Random Forest and XGBoost models.

PCA is fitted exclusively on the final training representation.

The original processed representation contains 390 features.

### Explained Variance Analysis

| Variance Threshold | Components | Actual Explained Variance |
|---|---:|---:|
| 90% | 18 | 90.0589% |
| 95% | 28 | 95.0335% |
| 99% | 80 | 99.0086% |

The 28-component and 80-component representations are selected
for model comparison.

The 18-component representation is analyzed but is not used
for supervised model training.

The original tuned model hyperparameters are retained to
isolate the effect of changing the feature representation.

### PCA Validation Results

| Model | Representation | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Random Forest | Without PCA | 8.7655 | 16.6694 | 0.8245 |
| Random Forest | PCA 28 | 12.1700 | 20.7550 | 0.7279 |
| Random Forest | PCA 80 | 11.3957 | 19.2044 | 0.7671 |
| XGBoost | Without PCA | 9.5180 | 16.0239 | 0.8378 |
| XGBoost | PCA 28 | 14.4698 | 25.0999 | 0.6021 |
| XGBoost | PCA 80 | 12.4514 | 20.4924 | 0.7348 |

Despite substantial dimensionality reduction, PCA deteriorates
validation performance for both investigated models.

A possible explanation is that PCA rotates the feature space,
making useful relationships less accessible to axis-aligned
tree splits.

Furthermore, preserving feature variance does not necessarily
preserve target-predictive information.

The original 390-dimensional representation is retained.

These findings apply to the investigated PCA configurations.
Separate hyperparameter optimization for PCA-based models was
not performed.

LDA is not applied to the ADR regression task because it is
a supervised dimensionality-reduction technique intended for
class-based targets.

## 11. Final Model Comparison

### Baseline versus Tuned Validation Performance

| Model | Configuration | MAE | MSE | RMSE | R2 |
|---|---|---:|---:|---:|---:|
| Decision Tree | Baseline | 10.5847 | 497.3208 | 22.3007 | 0.6859 |
| Decision Tree | Tuned | 11.9526 | 458.2779 | 21.4074 | 0.7106 |
| Random Forest | Baseline | 8.9057 | 282.3917 | 16.8045 | 0.8217 |
| Random Forest | Tuned | 8.7655 | 277.8681 | 16.6694 | 0.8245 |
| XGBoost | Baseline | 10.9989 | 348.1650 | 18.6592 | 0.7801 |
| XGBoost | Tuned | 9.5180 | 256.7666 | 16.0239 | 0.8378 |

### Generalization Analysis

| Tuned Model | Training R2 | Validation R2 | R2 Gap |
|---|---:|---:|---:|
| Decision Tree | 0.8920 | 0.7106 | 0.1814 |
| Random Forest | 0.9779 | 0.8245 | 0.1534 |
| XGBoost | 0.9213 | 0.8378 | 0.0835 |

XGBoost achieves the lowest validation RMSE, highest validation
R2, and smallest training-validation R2 gap among the final
tuned configurations.

Random Forest achieves the lowest validation MAE.

The final model is selected according to validation RMSE
before examining the held-out test results.

Selected model:

**Tuned XGBoost with the original feature representation
and Tweedie objective.**

## 12. Held-Out Test Evaluation

All six official baseline and tuned models are evaluated
on the unchanged 11,972-row test partition.

No model retraining, hyperparameter modification, additional
outlier removal, or prediction clipping is performed during
test evaluation.

### Final Test Results

| Model | Configuration | MAE | MSE | RMSE | R2 |
|---|---|---:|---:|---:|---:|
| Decision Tree | Baseline | 10.3158 | 452.9618 | 21.2829 | 0.7017 |
| Decision Tree | Tuned | 11.2039 | 408.7796 | 20.2183 | 0.7308 |
| Random Forest | Baseline | 8.5886 | 257.0105 | 16.0315 | 0.8307 |
| Random Forest | Tuned | 8.5285 | 256.7876 | 16.0246 | 0.8309 |
| XGBoost | Baseline | 10.4261 | 287.2472 | 16.9484 | 0.8108 |
| XGBoost | Tuned | 9.4299 | 255.7413 | 15.9919 | 0.8316 |

All evaluated models produce zero negative test predictions.

### Selected Model Performance

| Metric | Training | Validation | Testing |
|---|---:|---:|---:|
| MAE | 6.5163 | 9.5180 | 9.4299 |
| MSE | 121.7201 | 256.7666 | 255.7413 |
| RMSE | 11.0327 | 16.0239 | 15.9919 |
| R2 | 0.9213 | 0.8378 | 0.8316 |

The selected XGBoost model explains approximately 83.16% of
the observed ADR variance in the held-out test partition.

The validation and test RMSE values are closely aligned,
supporting consistent performance across the two partitions.

However, a training-to-test generalization gap remains.

The tuned Random Forest achieves a lower test MAE, while
the selected XGBoost achieves a slightly lower test RMSE.

The test RMSE difference between these two models is small,
and statistical significance has not been established.

The original validation-based model selection is preserved.

## 13. Project File Organization

### Core Regression Scripts

| Script | Purpose |
|---|---|
| adr_preprocessing.py | Final preprocessing and verification |
| train_adr_baselines.py | All three baseline models |
| tune_adr_models.py | Tuning, PCA, comparison, final testing, tolerance analysis and reporting |

### Historical Investigation Scripts

| Script | Purpose |
|---|---|
| Archived scripts | Historical experiments preserved in backup |

The historical scripts are retained to document the development
process. They are not required to execute the final regression
workflow.

## 14. Environment and Dependencies

Development environment:

- Python 3.11.9
- XGBoost 3.2.0
- Windows PowerShell
- Visual Studio Code
- Git

Required Python libraries:

- numpy
- pandas
- scipy
- scikit-learn
- matplotlib
- seaborn
- joblib

Install the required libraries if they are not already available:

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib xgboost==3.2.0
```

Exact versions of the remaining dependencies should be recorded
from the original development environment for full reproducibility.

### Viewing Existing Results

    python adr_preprocessing.py --verify
    python tune_adr_models.py --stage summary

### Reproducing the Complete Workflow

Use the project virtual environment and a fresh output setup. Existing results are protected.

    python adr_preprocessing.py
    python train_adr_baselines.py
    python tune_adr_models.py --model all
    python tune_adr_models.py --stage pca-analysis
    python tune_adr_models.py --stage pca
    python tune_adr_models.py --stage compare
    python tune_adr_models.py --stage test
    python tune_adr_models.py --stage tolerance
    python tune_adr_models.py --stage reports
    python tune_adr_models.py --stage summary


The test evaluation should only be executed after the final
model configuration has been selected using validation results.

The full workflow regenerates fitted models and processed data.
Existing generated artifacts may be overwritten when scripts
are rerun.

Hyperparameter searches may require substantial execution time
and disk space, particularly the Decision Tree grid search and
the initial Random Forest randomized search.

## 16. Output Organization

The official regression artifacts are stored under:

`outputs/ADR_Final/`

```text
ADR_Final/
|-- ADR_Train_Processed.csv.gz
|-- ADR_Validation_Processed.csv.gz
|-- ADR_Test_Processed.csv.gz
|-- ADR_Preprocessor.joblib
|-- ADR_Final_Split_Indices.csv
|-- ADR_Final_Validation_Report.csv
|
|-- Baseline/
|
|-- Tuning/
|   |-- decision_tree/
|   |-- random_forest/
|   |-- random_forest_focused/
|   |-- xgboost_focused/
|   |-- xgboost_extended/
|   |-- _Pipeline_Cache/
|
|-- Experiments/
|   |-- XGBoost_Without_Scaling/
|   |-- XGBoost_Tweedie/
|
|-- PCA/
|   |-- Model_Comparison/
|
|-- Final_Comparison/
|
|-- Test_Evaluation/
```

Additional historical artifacts are stored in:

- `outputs/ADR_Diagnostics/`
- `outputs/ADR_Outlier_Experiment/`

Generated outputs include:

- Evaluation metrics
- Hyperparameter search results
- Selected model configurations
- Prediction files
- Diagnostic plots
- PCA explained variance results
- Fitted preprocessing pipelines
- Trained regression models
- Model selection and test evaluation records

Large generated artifacts and temporary caches should remain
local rather than being included in the final submission.

## 17. Final Model Artifact

The selected fitted pipeline is stored at:

`outputs/ADR_Final/Tuning/xgboost_extended/ADR_Extended_Pipeline.joblib`

The pipeline contains:

1. The fitted ADR preprocessing transformer.
2. The tuned XGBoost regression model.

PCA is not included in the selected pipeline.

The pipeline accepts the original 19 selected features and
performs preprocessing internally before generating predictions.

For future application integration, the input schema and
categorical missing-value conventions must match those used
during training.

The final model selection record is stored at:

`outputs/ADR_Final/Final_Comparison/ADR_Selected_Model_Config.json`

The completed test evaluation record is stored at:

`outputs/ADR_Final/Test_Evaluation/ADR_Final_Test_Evaluation_Record.json`

The original model selection record is preserved as evidence
that selection occurred before held-out test evaluation.

## 18. Limitations

- The extreme ADR observation is not independently confirmed
  to be a data-entry error.
- Exact duplicate observations are retained because their
  reservation identities cannot be independently established.
- Feature availability at reservation creation is based on
  a conservative interpretation of the dataset.
- The group-based split is not a chronological split and does
  not establish performance under future temporal drift.
- Some additional tuning experiments were motivated by earlier
  validation findings. Therefore, the validation partition
  participated in the broader model-development process.
- PCA-based models were evaluated using fixed tuned
  hyperparameters rather than independently optimized settings.
- The Tweedie objective avoids negative predictions but does
  not generally produce exact zero predictions.
- The statistical significance of differences between the
  strongest models has not been established.
- Exact dependency versions and final repository commit
  provenance require additional documentation.
- Historical exploratory scripts are not all retained.
- The final application integration is outside the scope of
  the completed regression evaluation workflow.

## 19. Conclusion

The ADR regression module establishes a structured machine
learning workflow incorporating leakage-aware feature selection,
group-based data splitting, reusable preprocessing, controlled
outlier investigation, baseline evaluation, hyperparameter
optimization, dimensionality reduction, and held-out testing.

Among the investigated configurations, tuned XGBoost with
the Tweedie objective and original 390-dimensional feature
representation is selected according to validation RMSE.

The final model achieves:

- Test MAE: 9.4299
- Test MSE: 255.7413
- Test RMSE: 15.9919
- Test R2: 0.8316
- Negative test predictions: 0

The results demonstrate consistent validation and test
performance while preserving the non-negative nature of ADR
predictions without artificial prediction clipping.

The selected fitted pipeline provides the regression component
for subsequent integration into the hotel booking demand
application.