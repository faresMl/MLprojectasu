# Task B — Cancellation classification (`IsCanceled`)

**Prediction point:** immediately after the reservation is created.

## Features (`preprocessing.py`)
* Numeric (median imputation + StandardScaler): LeadTime, ArrivalDateYear, ArrivalDateWeekNumber,
  ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies,
  IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, ADR
* Categorical (constant imputation + one-hot, rare categories grouped, max 32 per column):
  ArrivalDateMonth, Meal, Country, MarketSegment, DistributionChannel, ReservedRoomType, DepositType, Agent
* Excluded for leakage / availability (reason saved in `outputs/classification/feature_policy.json`):
  ReservationStatus, ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList,
  Company, CustomerType, RequiredCarParkingSpaces, TotalOfSpecialRequests

## Split
StratifiedGroupKFold ≈ 60/20/20 train/validation/test. Identical booking profiles are one group,
so they never cross splits. 3-fold group-aware CV on the training split.

## Models
| Code | Model | Tuned grid (GridSearchCV, scoring = F1) |
|---|---|---|
| `model_a` | Logistic Regression | C ∈ {0.1, 1, 10}, class_weight ∈ {None, balanced} |
| `model_b` | Decision Tree | max_depth ∈ {6, 14, None}, min_samples_leaf ∈ {1, 10, 30} |
| `model_c` | Random Forest | n_estimators ∈ {100, 200}, max_depth ∈ {12, None}, min_samples_leaf ∈ {1, 5} |

**Selection criterion:** highest validation F1, tie-break ROC-AUC. The selected model is refit on
train+validation and evaluated **once** on the test split with `--eval-test`.

## Run (from the project root)
```powershell
python -m src.classification.baseline.model_a
python -m src.classification.baseline.model_b
python -m src.classification.baseline.model_c
python -m src.classification.tuned.model_a_tuned
python -m src.classification.tuned.model_b_tuned
python -m src.classification.tuned.model_c_tuned --eval-test
```
Outputs: `outputs/classification/{baseline,tuned}/` · Models: `artifacts/classification/`
