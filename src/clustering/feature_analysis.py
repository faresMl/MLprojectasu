from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import GroupShuffleSplit
from src.common.common_preprocessing import prepare_common_data

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/clustering'
OUT.mkdir(parents=True, exist_ok=True)

# 1. Load data and combine features
raw, flags = prepare_common_data(ROOT / 'data/raw/H2.csv')
df = raw.loc[~(flags['zero_guests'] | flags['missing_guest_count'])].copy()

for c in df.select_dtypes(include=['object', 'string']):
    s = df[c].astype('string').str.strip()
    df[c] = s.mask(s.str.upper().isin(['NULL', 'UNDEFINED', '']))

df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']
df['TotalGuests'] = df[['Adults', 'Children', 'Babies']].sum(axis=1, min_count=3)

# 2. Grouped dataset split
anchors = ['LeadTime', 'TotalNights', 'TotalGuests', 'TotalOfSpecialRequests']
groups = pd.util.hash_pandas_object(df[anchors], index=False).to_numpy()

def group_split(data, group_ids, size):
    splitter = GroupShuffleSplit(n_splits=1, train_size=size, random_state=42)
    return next(splitter.split(data, groups=group_ids))

train, rest = group_split(df, groups, .70)
v, t = group_split(df.iloc[rest], groups[rest], .50)

split = pd.Series(index=df.index, dtype='object', name='Split')

print('Original rows:', len(raw))
print('Excluded rows:', len(raw) - len(df))

for name, idx in [('train', train), ('validation', rest[v]), ('test', rest[t])]:
    split.iloc[idx] = name
    print(f'{name}: {len(idx):,} ({len(idx)/len(df):.2%})')

assert split.notna().all()
assert split.groupby(groups).nunique().max() == 1

split.to_csv(OUT / 'data_split.csv', index_label='RowID')
x = df.iloc[train].copy()

# 3. Features excluded or combined by domain knowledge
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
    'ArrivalDateDayOfMonth': 'Day of month outside segmentation objective',
    'DepositType': 'Closely tied to cancellation outcome'
}

combine = {
    'Adults': 'TotalGuests',
    'Children': 'TotalGuests',
    'Babies': 'TotalGuests',
    'StaysInWeekendNights': 'TotalNights',
    'StaysInWeekNights': 'TotalNights'
}

# 4. Statistical analysis (training data only)
audit = x.drop(columns=list(exclude))

cat = [c for c in audit if c == 'IsRepeatedGuest'
       or not pd.api.types.is_numeric_dtype(x[c])]

num = [c for c in audit if c not in cat]

stats = pd.DataFrame({
    'Missing_pct': x.isna().mean()*100,
    'Unique': x.nunique()
})

stats['Dominant_pct'] = [
    x[c].value_counts(normalize=True, dropna=False).max()*100
    for c in x
]

stats['Variance'] = x[num].var()
stats['Skewness'] = x[num].skew()

spearman = x[num].corr(method='spearman')

# 5. Bias-corrected Cramer's V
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

# 6. Correlation ratio (Eta)
def eta(category, values):
    data = pd.DataFrame({'cat': category, 'value': values}).dropna()

    g = data.groupby('cat')['value']
    mean = data['value'].mean()

    total = ((data['value'] - mean)**2).sum()
    between = (g.count() * (g.mean() - mean)**2).sum()

    return np.sqrt(between / total) if total > 0 else np.nan

mixed = pd.DataFrame({
    c: {n: eta(x[c], x[n]) for n in num}
    for c in cat
})

# 7. IQR outlier analysis
outliers = []

for c in num:
    s = x[c].dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1

    outside = (s < q1-1.5*iqr) | (s > q3+1.5*iqr)

    outliers.append({
        'Feature': c,
        'IQR': iqr,
        'Outlier_pct': 100*outside.mean() if iqr > 0 else np.nan,
        'P99.9': s.quantile(.999),
        'Max': s.max()
    })

# 8. Initial feature screening
def screen(c):
    row = stats.loc[c]

    if c in exclude:
        return 'Remove', exclude[c]

    if c in combine:
        return 'Combine', 'Included in ' + combine[c]

    if row.Missing_pct > 50:
        return 'Remove', 'More than 50% missing'

    if row.Unique <= 1:
        return 'Remove', 'Constant or all missing'

    if row.Dominant_pct > 95:
        return 'Defer', 'Near-constant; test rare segments separately'

    if c in cat and row.Unique > 30:
        return 'Defer', 'High cardinality; requires separate representation'

    return 'Candidate', 'Passed initial statistical screening'

decisions = {c: screen(c) for c in x}

# 9. Redundancy screening
candidates = [c for c in x if decisions[c][0] == 'Candidate']

candidates.sort(key=lambda c: (
    c != 'MarketSegment',
    stats.loc[c, 'Missing_pct'],
    c
))

selected = []

for c in candidates:

    if c in num:
        matrix, limit, method = spearman, .80, 'Spearman'
    else:
        matrix, limit, method = association, .70, "Cramer's V"

    for k in selected:
        if k in matrix.columns:
            value = abs(matrix.loc[c, k])

            if value >= limit:
                decisions[c] = 'Defer', f'Redundant with {k}: {method}={value:.3f}'
                break

    if decisions[c][0] == 'Candidate':
        selected.append(c)
        decisions[c] = 'Keep', 'Passed screening and redundancy checks'

if 'ADR' in selected:
    decisions['ADR'] = 'Keep', 'Historical recorded rate; compare without ADR'

without_adr = [c for c in selected if c != 'ADR']

if not set(anchors).issubset(without_adr):
    raise ValueError('Grouping anchors changed; review split before modeling.')

# 10. Save decisions and statistical results
for c, (decision, reason) in decisions.items():
    row = stats.loc[c]

    stats.loc[c, 'Decision'] = decision
    stats.loc[c, 'Reason'] = (
        f'{reason}; missing={row.Missing_pct:.2f}%; '
        f'dominant={row.Dominant_pct:.2f}%; unique={int(row.Unique)}'
    )

stats.to_csv(OUT / 'feature_analysis.csv', index_label='Feature')
spearman.to_csv(OUT / 'spearman_correlation.csv')
association.to_csv(OUT / 'categorical_association.csv')
mixed.to_csv(OUT / 'mixed_association.csv')

pd.DataFrame(outliers).to_csv(OUT / 'outlier_analysis.csv', index=False)

pd.DataFrame({'Feature': selected}).to_csv(
    OUT / 'selected_features.csv', index=False
)

pd.DataFrame({'Feature': without_adr}).to_csv(
    OUT / 'selected_features_no_adr.csv', index=False
)

print('\nCOMPLETE FEATURE ANALYSIS:')
print(stats[['Missing_pct', 'Unique', 'Dominant_pct', 'Decision', 'Reason']].round(2).to_string())

print('\nSET A:', len(selected), 'features', selected)
print('\nSET B:', len(without_adr), 'features', without_adr)

print('\nFeature analysis completed.')
print('Results saved in:', OUT)