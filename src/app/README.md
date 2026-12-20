# H2 City Hotel — Streamlit GUI

End-to-end web application for the CSE382 project (regression of `ADR`,
classification of `IsCanceled`, clustering, PCA/LDA and model comparison).
Inference always loads the saved artifacts in `artifacts/`; nothing is retrained when the app starts.

## 1. Setup (Windows PowerShell, from the project root `MLprojectasu/`)

```powershell
py -3.11 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Run the GUI

```powershell
venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

or double-click `run_app.bat` (creates `venv` and installs requirements on the first run).
The app opens at http://localhost:8501.

## 3. Pages

| Page | What it does |
|---|---|
| Home (`streamlit_app.py`) | Dataset overview, data quality, EDA plots, leakage policy, artifact status |
| 1 Regression | Predict ADR for a booking; baseline vs tuned and test results; tuning search spaces; build pipelines |
| 2 Classification | Predict cancellation probability; metrics, confusion matrix, ROC/PR plots; grid-search results; train/tune |
| 3 Clustering | Assign a booking to a K-Means / GMM / DBSCAN segment; metrics, PCA plots, cluster profiles; run scripts |
| 4 Dimensionality Reduction | Regression with/without PCA; classification original vs PCA vs LDA |
| 5 Model Comparison | All model families side by side and the selected (deployed) models |

## 4. Regenerating the artifacts (they are not included in the submission ZIP)

Run from the project root with the venv active (`$env:PYTHONPATH="."` if needed):

```powershell
# Data checks + EDA
python -m src.common.final_validation
python -m src.common.eda

# Regression (ADR) - Models A, B, C baseline + tuned, then evaluation
python -m src.regression.baseline.models
python -m src.regression.tuned.models_tuned
python -m src.regression.evaluation

# Classification
python -m src.classification.baseline.model_a
python -m src.classification.baseline.model_b
python -m src.classification.baseline.model_c
python -m src.classification.tuned.model_a_tuned
python -m src.classification.tuned.model_b_tuned
python -m src.classification.tuned.model_c_tuned --eval-test

# Clustering
python -m src.clustering.baseline.model_a
python -m src.clustering.tuned.model_a_tuned
python -m src.clustering.baseline.model_b
python -m src.clustering.tuned.model_b_tuned
python -m src.clustering.baseline.model_c
python -m src.clustering.tuned.model_c_tuned --tune
python -m src.clustering.tuned.model_c_tuned --final
python -m src.clustering.evaluation

# PCA / LDA (classification)
python -m src.dimensionality.pca
python -m src.dimensionality.lda
```

Shortcut for everything: `python main.py train`, `python main.py tune`, `python main.py evaluate`.
The same commands are available as buttons in the *Train / tune* / *Run* tabs of each page.

## 5. Selected models

* **Regression:** XGBoost (Tweedie 1.5), tuned, without PCA — lowest validation RMSE.
* **Classification:** highest validation F1 (tie-break ROC-AUC) among the six baseline/tuned models.
