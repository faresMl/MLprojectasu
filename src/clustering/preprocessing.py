from pathlib import Path
import pandas as pd
from src.common.common_preprocessing import prepare_common_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/clustering'

# Load and clean data
df, flags = prepare_common_data(ROOT / 'data/raw/H2.csv')
df = df.loc[~(flags['zero_guests'] | flags['missing_guest_count'])].copy()

for c in df.select_dtypes(include=['object', 'string']):
    s = df[c].astype('string').str.strip()
    df[c] = s.mask(s.str.upper().isin(['NULL', 'UNDEFINED', '']))

# Combined features
df['TotalGuests'] = df['Adults'] + df['Children'] + df['Babies']
df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']

# Load selected features and split
features = pd.read_csv(OUT / 'selected_features.csv')['Feature'].tolist()
split = pd.read_csv(OUT / 'data_split.csv', index_col='RowID')['Split']

train, val, test = [
    df.loc[split[split == s].index, features].copy()
    for s in ['train', 'validation', 'test']
]

# Check missing values
print('Training:', train.isna().sum().sum())
print('Validation:', val.isna().sum().sum())
print('Testing:', test.isna().sum().sum())

# Outlier treatment


# The 99.9th percentile is a threshold that separates approximately the lowest 99.9% of values from the highest 0.1%.
# Calculate the ADR cap using the training 99.9th percentile
# to prevent data leakage and reduce the influence of extreme values.
cap = train['ADR'].quantile(0.999)

# Apply the same cap to all datasets for consistent preprocessing.
# Values above the cap are reduced without removing observations.
for data in [train, val, test]:
    data['ADR'] = data['ADR'].clip(upper=cap)

# Display the threshold and verify that capping was applied correctly.
print('ADR threshold:', cap)
print('Maximum ADR after treatment:', train['ADR'].max())


# Numerical scaling
# Import StandardScaler for numerical feature standardization.
from sklearn.preprocessing import StandardScaler

# Identify numerical columns and store their names in a list.
num = train.select_dtypes(include='number').columns.tolist()

# Initialize the scaler.
# Standardization formula: Z = (X - mean) / standard deviation.
scaler = StandardScaler()

# Learn the mean and standard deviation from training data,
# then transform the training features.
train[num] = scaler.fit_transform(train[num])

# Transform validation data using the training statistics
# to prevent data leakage and maintain consistent scaling.
val[num] = scaler.transform(val[num])

# Apply the same fitted scaler to unseen test data.
test[num] = scaler.transform(test[num])


print('\nNumerical features:', num)
print('\nMean:', train[num].mean().round(4))
print('\nStandard deviation:', train[num].std(ddof=0).round(4))

# Categorical encoding
# ============================================================
# CATEGORICAL ENCODING
# ============================================================


# I use One-Hot Encoding to convert categorical features into binary numerical columns, allowing clustering algorithms to calculate distances without introducing artificial ordering.
# Import OneHotEncoder to convert categories into binary numerical columns.
from sklearn.preprocessing import OneHotEncoder

# Identify categorical features by excluding numerical features.
cat = [c for c in features if c not in num]

# Initialize the encoder.
# handle_unknown='ignore': encode unseen categories as all zeros.
# sparse_output=False: return a dense numerical array.
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

# Learn categories from training data and convert them into binary columns.
train_cat = encoder.fit_transform(train[cat])

# Transform validation data using the same learned categories.
val_cat = encoder.transform(val[cat])

# Transform test data without refitting to prevent data leakage.
test_cat = encoder.transform(test[cat])

print('\nCategorical features:', cat)
print('Columns after encoding:', train_cat.shape[1])

# Combine numerical and categorical columns
import numpy as np

X_train = np.hstack([train[num], train_cat])
X_val = np.hstack([val[num], val_cat])
X_test = np.hstack([test[num], test_cat])

# Final validation
for name, data in zip(['Training', 'Validation', 'Testing'],
                      [X_train, X_val, X_test]):

    print(name, 'shape:', data.shape)

    assert np.isfinite(data).all()
    assert data.shape[1] == X_train.shape[1]

print('Preprocessing completed successfully.')