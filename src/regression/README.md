# Task A — ADR Regression

Predict **ADR** (Average Daily Rate) of a City Hotel booking **at the moment the reservation is created**.

## Files

| File | Role |
|---|---|
| `preprocessing.py` | Entry point for the feature policy, frozen split and preprocessor (re-exports `adr_preprocessing.py`) |
| `baseline/models.py` | Models A, B, C untuned → `artifacts/regression/ADR_<model>_Baseline_Pipeline.joblib` |
| `tuned/models_tuned.py` | Models A, B, C with the best hyperparameters, search spaces → `ADR_<model>_Tuned_Pipeline.joblib` |
| `evaluation.py` | MAE / MSE / RMSE / R² of all 6 pipelines on validation and test → `outputs/regression/` |
| `adr_preprocessing.py` | Team code: features, duplicate-safe 70/15/15 split, `build_adr_preprocessor()` |
| `train_adr_baselines.py` | Team code: original baseline experiment |
| `tune_adr_models.py` | Team code: GridSearch/RandomizedSearch, PCA, comparison, one-time test, tolerance analysis |
| `common_preprocessing.py` | Team code: shared H2 loading (NULL → missing) |
| `README_ADR.md` | Full technical documentation of the ADR experiments |
| `outputs/` | All original ADR experiment results (tuning, PCA, test evaluation, diagnostics) |

## Models

| | Model | Baseline | Tuned (best configuration) |
|---|---|---|---|
| A | Decision Tree | default, squared error | min_samples_leaf=5, min_samples_split=20 |
| B | Random Forest | 100 trees | 200 trees, max_features=1.0 |
| C | XGBoost (Tweedie 1.5) | default | 500 trees, learning_rate=0.2, max_depth=6 |

Tuning: GridSearchCV / RandomizedSearchCV, **GroupKFold** on the training split,
metric **RMSE**; the preprocessor is fitted inside each fold. Print the search spaces with
`python -m src.regression.tuned.models_tuned --show`.

## Results

| Model | Config | Val MAE | Val RMSE | Val R² | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|---:|---:|---:|
| **C XGBoost** ⭐ | **Tuned** | 9.518 | **16.024** | 0.838 | 9.430 | 15.992 | 0.832 |
| B Random Forest | Tuned | 8.766 | 16.669 | 0.825 | 8.529 | 16.025 | 0.831 |
| B Random Forest | Baseline | 8.906 | 16.805 | 0.822 | 8.589 | 16.032 | 0.831 |
| C XGBoost | Baseline | 10.999 | 18.659 | 0.780 | 10.426 | 16.948 | 0.811 |
| A Decision Tree | Tuned | 11.953 | 21.407 | 0.711 | 11.204 | 20.218 | 0.731 |
| A Decision Tree | Baseline | 10.585 | 22.301 | 0.686 | 10.316 | 21.283 | 0.702 |

**Selection criterion:** lowest validation RMSE → XGBoost (Tweedie) tuned, without PCA.
The test split was evaluated once, after the selection was frozen.

## Run (from the project root, `PYTHONPATH=.`)

```powershell
python -m src.regression.preprocessing          # feature policy + split sizes
python -m src.regression.baseline.models        # Models A, B, C baseline
python -m src.regression.tuned.models_tuned     # Models A, B, C tuned
python -m src.regression.evaluation             # metrics, comparison, figures
```
