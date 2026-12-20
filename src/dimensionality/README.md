# PCA and LDA

| File | What it does |
|---|---|
| `pca.py` | Fits the classification preprocessor + full PCA on the **training** split, saves the explained-variance table and scree/cumulative plots, keeps the components for 95% variance (116 → 34), and compares Logistic Regression and Decision Tree **with vs without PCA** on the validation split. |
| `lda.py` | Logistic Regression with **original vs PCA vs LDA** features (LDA has 1 component for a binary target). |

Both reuse `src/classification` (`build_pipeline`, `evaluate_classifier`, `load_prepared_splits`),
so PCA/LDA are fitted inside the model pipeline on training data only. The test split is not used.

The regression PCA study (390 features; 3 models with and without PCA) is part of the regression
module: `src/regression/outputs/ADR_Final/PCA/`.

```powershell
python -m src.dimensionality.pca
python -m src.dimensionality.lda
```
Outputs: `outputs/dimensionality/`
