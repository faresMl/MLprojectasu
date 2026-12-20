# CSE382 — City Hotel (H2) Booking Demand: End-to-End Machine Learning

Regression of **ADR**, classification of **IsCanceled**, unsupervised **clustering** of bookings,
**PCA/LDA**, hyperparameter tuning, model comparison, a **Streamlit GUI** and a **CLI** (`main.py`), all
loading saved pipelines for inference.

| | |
|---|---|
| **GitHub repository** | [MLprojectasu](https://github.com/faresMl/MLprojectasu) |
| **Tested code commit SHA** | `e8969b6b9efb4e9090c9759fffd3c3d1d36fab24` |
| **Team** | See final project report for team members and IDs |
| Dataset | H2.csv — 79,330 bookings × 31 source variables (`data/raw/H2.csv`) |
| Report | [`reports/Project_Report.md`](reports/Project_Report.md) (includes the Leakage Audit) |
| Python | 3.11 |

Column names in the code are the original source labels (`IsCanceled`, `LeadTime`, `ADR`, …); no renaming is applied.

---

## 1. Setup (Windows PowerShell, from this folder)

```powershell
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 2. Run the application

```powershell
python main.py app                # or: python -m streamlit run app\streamlit_app.py
```

Or double-click **`run_app.bat`** (creates `venv` and installs the requirements on the first run).
The GUI opens at http://localhost:8501.

| Page | What you can do |
|---|---|
| Home | Dataset overview, data quality, EDA figures, leakage policy, artifact status |
| 1 Regression | Predict ADR (all 6 saved models compared), load a real **test** booking and compare with its true ADR, evaluation tables/figures, tuning search spaces, rebuild models |
| 2 Classification | Cancellation probability + risk level + adjustable threshold, real **test** booking vs true outcome, ADR filled from the regression model, metrics, confusion matrix, ROC/PR curves, grid searches, train/tune buttons |
| 3 Clustering | Assign a booking to a K-Means / GMM / DBSCAN segment, unified evaluation, PCA plots, cluster interpretation, tuning results, run buttons |
| 4 Dimensionality Reduction | Regression with/without PCA; classification original vs PCA vs LDA |
| 5 Model Comparison | Every model family, baseline vs tuned, and the deployed models |

## 3. Command-line interface

```powershell
python main.py analyze                                  # data validation + EDA tables/figures
python main.py train    --task all                      # baseline models (regression, classification, clustering)
python main.py tune     --task all                      # tuned models
python main.py tune     --task classification --model random_forest --eval-test   # one-time test of the selected classifier
python main.py evaluate --task all                      # comparison tables + figures for every task
python main.py cluster  --algorithm kmeans --tuned
python main.py reduce                                   # PCA and LDA experiments
python main.py predict  --task regression               # predict a held-out test booking (or --row N)
python main.py predict  --task classification
python main.py test                                     # smoke tests
```

`--task` is `regression | classification | clustering | all`; `--model` is one of
`decision_tree random_forest xgboost` (regression), `logistic decision_tree random_forest` (classification),
`kmeans gmm dbscan` (clustering).

Every command runs a module in `src/`; the modules can also be run directly, e.g.
`python -m src.regression.evaluation` (set `$env:PYTHONPATH = "."` first).

Trained models are **not** included in the submission ZIP (project rule).
`python main.py train` + `python main.py tune` regenerate them into `artifacts/`.

## 4. Repository structure

```
MLprojectasu/
├── main.py                     CLI entry point
├── data/                       raw/H2.csv, processed/, README.md
├── src/
│   ├── common/                 shared loading, audit, validation, eda.py
│   ├── regression/             Task A - ADR
│   │   ├── preprocessing.py    feature policy, grouped split, preprocessor
│   │   ├── evaluation.py       MAE / MSE / RMSE / R2, baseline vs tuned, figures
│   │   ├── baseline/models.py  Models A, B, C (Decision Tree, Random Forest, XGBoost)
│   │   ├── tuned/models_tuned.py
│   │   └── adr_*.py, tune_adr_models.py, outputs/   original ADR experiment code + results
│   ├── classification/         Task B - IsCanceled (Logistic, Decision Tree, Random Forest)
│   │   ├── preprocessing.py, evaluation.py, baseline/, tuned/
│   ├── clustering/             Task C - K-Means, GMM, DBSCAN
│   │   ├── preprocessing.py, evaluation.py, feature_analysis.py, visualization.py, baseline/, tuned/
│   └── dimensionality/         pca.py, lda.py
├── app/                        Streamlit GUI (streamlit_app.py + pages/)
├── outputs/                    eda/, regression/, classification/, clustering/, dimensionality/
├── artifacts/                  saved pipelines / models (generated locally, not in the ZIP)
├── reports/                    Project_Report.md
├── tests/                      test_project.py
├── requirements.txt
└── README.md
```

## 5. Final results

| Task | Deployed model | Selection criterion | Result |
|---|---|---|---|
| Regression (ADR) | XGBoost (Tweedie 1.5), tuned, no PCA | Lowest validation RMSE | Val RMSE 16.02, R² 0.838 · **Test RMSE 15.99, MAE 9.43, R² 0.832** |
| Classification (IsCanceled) | Random Forest, tuned | Highest validation F1 (tie-break ROC-AUC) | Val F1 0.758 · **Test F1 0.760, ROC-AUC 0.911, accuracy 0.814** |
| Clustering | K-Means k = 6 (GMM k = 3, DBSCAN 2 clusters + noise compared) | Validation Silhouette, DBI, min. cluster size | K-Means val Silhouette 0.142, DBI 1.85 |
| PCA / LDA | — | — | PCA lowered every supervised score; LDA (1 dim) ≈ original features for Logistic Regression |

Full tables: `outputs/regression/ADR_Evaluation_Summary.csv`,
`outputs/classification/classification_model_comparison.csv`,
`outputs/clustering/clustering_evaluation_summary.csv`, `outputs/dimensionality/`.

## 6. Leakage prevention (summary — details in the report)

* **Regression** — prediction at reservation creation: excludes IsCanceled, ReservationStatus(Date),
  AssignedRoomType, BookingChanges, DaysInWaitingList, DepositType, parking/special requests, Company.
* **Classification** — prediction right after booking creation: excludes the outcome fields and every
  field that can change later (`outputs/classification/feature_policy.json`).
* **Clustering** — outcomes are never inputs nor used to tune hyperparameters.
* Grouped splits keep duplicate bookings in one partition; preprocessing, PCA/LDA and tuning are fitted on
  training data (CV folds) only; the test set is evaluated once after model selection.
