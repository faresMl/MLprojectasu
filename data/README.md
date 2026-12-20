# Data

| Path | Content |
|---|---|
| `raw/H2.csv` | City Hotel (H2) booking demand dataset — 79,330 bookings × 31 source variables (António, Almeida & Nunes, *Data in Brief* 22, 2019). Never modified by the code. |
| `processed/` | Reserved for processed data. Every pipeline preprocesses in memory from `raw/H2.csv`, so nothing is required here. |

Source mirror: https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv
Original article: https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/

Column names use the original source labels (e.g. `IsCanceled`, `LeadTime`, `ADR`).
Shared loading (`src/common/common_preprocessing.py`) converts the text marker `NULL`
in `Agent` and `Company` into real missing values and creates data-quality flags
(zero guests, missing guest count, zero ADR, ADR > 500, duplicate groups) without
deleting rows.

Note: the regression module (`src/regression`) is self-contained and reads its own copy
at `src/regression/data/raw/H2.csv` (identical file).
