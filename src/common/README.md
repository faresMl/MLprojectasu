# Common data preparation

| File | Purpose |
|---|---|
| `common_preprocessing.py` | `prepare_common_data()` — loads `data/raw/H2.csv`, converts `NULL` in `Agent`/`Company` to missing values, returns the 31-column data plus data-quality flags. No rows are deleted and no model-specific imputation/encoding happens here. Used by classification and clustering. |
| `audit_h2.py` | Initial audit: dimensions, data types, missing values, duplicates, value ranges. |
| `investigate_h2.py` | Searches for missing values hidden as text (NULL, NA, ?, …) and other placeholders. |
| `investigate_relationships.py` | Investigates zero guests vs zero ADR, duplicate records, market segments with zero ADR, and extreme ADR values. |
| `eda.py` | Saves EDA evidence to `outputs/eda/`: overview, per-column summary, skewness, missing values, ADR / skew / cancellation / correlation figures. |
| `final_validation.py` | Read-only logical-integrity checks of the prepared dataset before it is handed to the task teams. |

Run from the project root, e.g. `python -m src.common.final_validation`
(`audit_h2.py` and `investigate_h2.py` read the relative path `data/raw/H2.csv`, so run them from the root as well).
