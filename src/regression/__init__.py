"""Task A - ADR regression package.

The team's original ADR code (adr_preprocessing.py, train_adr_baselines.py,
tune_adr_models.py, common_preprocessing.py) lives in this folder unchanged.
Those files import each other by top-level name (``from adr_preprocessing
import ...``) and the saved pipelines reference that name, so this folder is
added to ``sys.path`` once, here.

Package layout (same as classification / clustering):
    preprocessing.py         feature policy, split and preprocessor (re-exported)
    evaluation.py            MAE / MSE / RMSE / R2 for every saved pipeline
    baseline/models.py       Models A, B, C - untuned (Decision Tree, Random Forest, XGBoost)
    tuned/models_tuned.py    Models A, B, C - tuned (search spaces + best configurations)
"""

import sys
from pathlib import Path

REGRESSION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REGRESSION_DIR.parents[1]

if str(REGRESSION_DIR) not in sys.path:
    sys.path.insert(0, str(REGRESSION_DIR))