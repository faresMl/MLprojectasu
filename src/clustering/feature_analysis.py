from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import GroupShuffleSplit
from src.common.common_preprocessing import prepare_common_data

# 1. Load data and create features
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/clustering'
OUT.mkdir(parents=True, exist_ok=True)
raw, flags = prepare_common_data(ROOT / 'data/raw/H2.csv')
df = raw.loc[~(flags['zero_guests'] | flags['missing_guest_count'])].copy()

for c in df.select_dtypes(include=['object', 'string']):
    s = df[c].astype('string').str.strip()
    df[c] = s.mask(s.str.upper().isin(['NULL', 'UNDEFINED', '']))

df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']
df['TotalGuests'] = df[['Adults', 'Children', 'Babies']].sum(axis=1, min_count=3)

# 2. Grouped train/validation/test split
anchors = ['LeadTime', 'TotalNights', 'TotalGuests', 'TotalOfSpecialRequests']
groups = pd.util.hash_pandas_object(df[anchors], index=False).to_numpy()

train, rest = next(GroupShuffleSplit(n_splits=1, train_size=.70, random_state=42)
                   .split(df, groups=groups))

v, t = next(GroupShuffleSplit(n_splits=1, train_size=.50, random_state=42)
            .split(df.iloc[rest], groups=groups[rest]))

split = pd.Series(index=df.index, dtype='object', name='Split')

print('Original rows:', len(raw))
print('Excluded rows:', len(raw) - len(df))

for name, idx in [('train', train), ('validation', rest[v]), ('test', rest[t])]:
    split.iloc[idx] = name
    print(f'{name}: {len(idx):,} ({len(idx)/len(df):.2%})')

assert split.notna().all()
assert pd.DataFrame({'group': groups, 'split': split.to_numpy()}).groupby('group')['split'].nunique().max() == 1

split.to_csv(OUT / 'data_split.csv', index_label='RowID')
x = df.iloc[train].copy()

# 3. Domain rules: historical segmentation without final outcomes
exclude = {
    'IsCanceled': 'Final booking outcome',
    'ReservationStatus': 'Final booking outcome',
    'ReservationStatusDate': 'Final outcome timing',
    'Agent': 'Identifier, not a quantitative measurement',
    'Company': 'Identifier, not a quantitative measurement',
    'AssignedRoomType': 'Later hotel assignment',
    'BookingChanges': 'Later booking changes',
    'DaysInWaitingList': 'Timing-sensitive waiting history',
    'ArrivalDateYear': 'Calendar period, outside segmentation objective',
    'ArrivalDateWeekNumber': 'Overlapping calendar representation',
    'ArrivalDateDayOfMonth': 'Day of month outside segmentation objective'
}

combine = {'Adults': 'TotalGuests', 'Children': 'TotalGuests', 'Babies': 'TotalGuests',
           'StaysInWeekendNights': 'TotalNights', 'StaysInWeekNights': 'TotalNights'}

# 4. Missingness, cardinality, variability and skewness
stats = pd.DataFrame({
    'Missing_pct': x.isna().mean()*100,
    'Unique': x.nunique(),
    'Dominant_pct': [x[c].value_counts(normalize=True, dropna=False).max()*100 for c in x]
})

audit_cols = [c for c in x if c not in exclude]
cat = [c for c in audit_cols if c == 'IsRepeatedGuest' or not pd.api.types.is_numeric_dtype(x[c])]
num = [c for c in audit_cols if c not in cat]

stats['Variance'] = x[num].var()
stats['Skewness'] = x[num].skew()
spearman = x[num].corr(method='spearman')

# 5. Bias-corrected Cramer's V (categorical association)
def cramers_v(a, b):
    table = pd.crosstab(a, b)
    r, c = table.shape
    n = table.to_numpy().sum()

    if min(r, c) < 2 or n <= 1:
        return np.nan

    chi2 = chi2_contingency(table, correction=False)[0]
    phi = max(0, chi2/n - (r-1)*(c-1)/(n-1))
    d = min(r-1-(r-1)**2/(n-1), c-1-(c-1)**2/(n-1))

    return np.sqrt(phi/d) if d > 0 else np.nan

association = pd.DataFrame(np.eye(len(cat)), index=cat, columns=cat)

for a, b in combinations(cat, 2):
    association.loc[a, b] = association.loc[b, a] = cramers_v(x[a], x[b])

# 6. Correlation ratio (numerical-categorical association)
def eta(category, values):
    data = pd.DataFrame({'cat': category, 'value': values}).dropna()
    g = data.groupby('cat')['value']
    mean = data['value'].mean()
    denominator = ((data['value'] - mean)**2).sum()
    numerator = (g.count() * (g.mean() - mean)**2).sum()

    return np.sqrt(numerator / denominator) if denominator > 0 else np.nan

mixed = pd.DataFrame({c: {n: eta(x[c], x[n]) for n in num} for c in cat})

# 7. IQR outlier analysis (skip zero IQR)
outliers = []

for c in num:
    s = x[c].dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1

    pct = 100*((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).mean() if iqr > 0 else np.nan

    outliers.append({
        'Feature': c, 'IQR': iqr, 'Outlier_pct': pct,
        'P99.9': s.quantile(.999), 'Max': s.max()
    })

# 8. Semi-automatic screening
# Thresholds: missing >50%, dominant >95%, categories >30.
decisions = {}

for c, row in stats.iterrows():
    if c in exclude:
        decisions[c] = ('Remove', exclude[c])
    elif c in combine:
        decisions[c] = ('Combine', 'Included in ' + combine[c])
    elif row.Missing_pct > 50:
        decisions[c] = ('Remove', 'More than 50% missing')
    elif row.Unique <= 1:
        decisions[c] = ('Remove', 'Constant or all missing')
    elif row.Dominant_pct > 95:
        decisions[c] = ('Defer', 'Near-constant; test rare segments separately')
    elif c in cat and row.Unique > 30:
        decisions[c] = ('Defer', 'High cardinality; requires separate representation')
    else:
        decisions[c] = ('Candidate', 'Passed initial statistical screening')

# 9. Redundancy screening: prefer MarketSegment, then lower missingness
candidates = [c for c in x if decisions[c][0] == 'Candidate']
candidates.sort(key=lambda c: (c != 'MarketSegment', stats.loc[c, 'Missing_pct'], c))

selected = []

for c in candidates:
    for k in selected:
        if c in num and k in num:
            value, threshold, method = abs(spearman.loc[c, k]), .80, 'Spearman'
        elif c in cat and k in cat:
            value, threshold, method = association.loc[c, k], .70, "Cramer's V"
        else:
            continue

        if value >= threshold:
            decisions[c] = ('Defer', f'Redundant with {k}: {method}={value:.3f}')
            break
    else:
        selected.append(c)
        decisions[c] = ('Keep', 'Passed screening and redundancy checks')

# 10. Alternative representation without ADR
if 'ADR' in selected:
    decisions['ADR'] = ('Keep', 'Historical recorded rate; compare without ADR')

without_adr = [c for c in selected if c != 'ADR']

if not set(anchors).issubset(without_adr):
    raise ValueError('Grouping anchors changed; review split before modeling.')

# 11. Document the statistical justification
for c, (decision, reason) in decisions.items():
    row = stats.loc[c]
    stats.loc[c, 'Decision'] = decision
    stats.loc[c, 'Reason'] = (
        f'{reason}; missing={row.Missing_pct:.2f}%; '
        f'dominant={row.Dominant_pct:.2f}%; unique={int(row.Unique)}'
    )

# 12. Save all results
stats.to_csv(OUT / 'feature_analysis.csv', index_label='Feature')

for name, table in [('spearman_correlation', spearman),
                    ('categorical_association', association),
                    ('mixed_association', mixed)]:
    table.to_csv(OUT / f'{name}.csv')

for name, table in [('outlier_analysis', pd.DataFrame(outliers)),
                    ('selected_features', pd.DataFrame({'Feature': selected})),
                    ('selected_features_no_adr', pd.DataFrame({'Feature': without_adr}))]:
    table.to_csv(OUT / f'{name}.csv', index=False)

# 13. Display results
print('\nCOMPLETE FEATURE ANALYSIS:')
print(stats[['Missing_pct', 'Unique', 'Dominant_pct', 'Decision', 'Reason']].round(2).to_string())

print('\nCANDIDATE SET A:')
print(selected)

print('\nCANDIDATE SET B (WITHOUT ADR):')
print(without_adr)

print('\nNumber of features in A:', len(selected))
print('Number of features in B:', len(without_adr))
print('\nFeature analysis completed.')
print('Results saved in:', OUT)