from pathlib import Path  
from itertools import combinations 
import numpy as np  
import pandas as pd  
from scipy.stats import chi2_contingency  
from sklearn.model_selection import GroupShuffleSplit  
from src.common.common_preprocessing import prepare_common_data  # Our shared data-cleaning function.



ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/clustering'


OUT.mkdir(parents=True, exist_ok=True)



# flags: Boolean indicators identifying data-quality problems. 
raw, flags = prepare_common_data(ROOT / 'data/raw/H2.csv')

# Remove bookings with zero guests OR missing guest counts.
df = raw.loc[~(flags['zero_guests'] | flags['missing_guest_count'])].copy()



# c:  column
# select_dtypes(): Select columns containing text.

for c in df.select_dtypes(include=['object', 'string']):

    s = df[c].astype('string').str.strip()

    # mask(): Replace matching values with missing values (NA).
    df[c] = s.mask(s.str.upper().isin(['NULL', 'UNDEFINED', '']))


# TotalNights = Weekend nights + Weekday nights.
df['TotalNights'] = df['StaysInWeekendNights'] + df['StaysInWeekNights']

# TotalGuests = Adults + Children + Babies.
df['TotalGuests'] = df[['Adults', 'Children', 'Babies']].sum(axis=1, min_count=3)

# anchors: List of features defining a core booking profile.
anchors = ['LeadTime', 'TotalNights', 'TotalGuests', 'TotalOfSpecialRequests']

# hash_pandas_object():  identifier
# Identical anchor values produce the same group ID So they cant be use twice in traning for ex.
groups = pd.util.hash_pandas_object(df[anchors], index=False).to_numpy()


def group_split(data, group_ids, size):
    # Inputs: What Will Be Split & Group IDs & 0.70% For the First Part 

    
    # random_state=42: Ensure reproducibility & # n_splits=1: Perform one split.
    splitter = GroupShuffleSplit(n_splits=1, train_size=size, random_state=42)

    # next(): Retrieves the first generated split.
    return next(splitter.split(data, groups=group_ids))


# Approximately 70% training, 15% validation and 15% testing.
train, rest = group_split(df, groups, .70)


# v and t are positions relative to the remaining dataset.
v, t = group_split(df.iloc[rest], groups[rest], .50)

# split: Series storing each booking's partition name.
split = pd.Series(index=df.index, dtype='object', name='Split')

print('Original rows:', len(raw))
print('Excluded rows:', len(raw) - len(df))


# assigns every booking to its corresponding dataset partition (training, validation or testing)
for name, idx in [('train', train), ('validation', rest[v]), ('test', rest[t])]:
    split.iloc[idx] = name
    print(f'{name}: {len(idx):,} ({len(idx)/len(df):.2%})')



# assert check whether a condition is true before allowing the program to continue.
assert split.notna().all()  # Every Part of the Data Knows its what /3

# to make sure that the same data is nit saved twich in the any of the /3
assert split.groupby(groups).nunique().max() == 1

# Save the same split for use by every clustering model.
split.to_csv(OUT / 'data_split.csv', index_label='RowID')

x = df.iloc[train].copy()



exclude = {

    # original booking is made these may not be avaliable 
    'IsCanceled': 'Final booking outcome',
    'ReservationStatus': 'Final booking outcome',
    'ReservationStatusDate': 'Final outcome timing',

    # These are identification numbers, not actual numerical measurements.
    'Agent': 'Identifier, not a quantitative measurement',
    'Company': 'Identifier, not a quantitative measurement',

    # May contain information that becomes available or changes after the original booking.
    'AssignedRoomType': 'Later hotel assignment',
    'BookingChanges': 'Later booking changes',
    'DaysInWaitingList': 'Timing-sensitive waiting history',

    # similar seasonal booking patterns, despite occurring in different years and on different days.
    'ArrivalDateYear': 'Calendar period, outside segmentation objective',
    'ArrivalDateWeekNumber': 'Overlapping calendar representation',
    'ArrivalDateDayOfMonth': 'Day of month outside segmentation objective',

    # with cancellation behaviour, and we wanted to focus on broader booking characteristics.
    'DepositType': 'Closely tied to cancellation outcome'
}


# Prevent the same information from being represented twice.
combine = {
    'Adults': 'TotalGuests',
    'Children': 'TotalGuests',
    'Babies': 'TotalGuests',
    'StaysInWeekendNights': 'TotalNights',
    'StaysInWeekNights': 'TotalNights'
}



# relationships between features using training data only.

# removes what was excluded early 
audit = x.drop(columns=list(exclude))



# Identify feature types


# cat: List of categorical feature names array /list 
# is_numeric_dtype(): Check if a column has a numerical data type.
# For Loop 3di 
cat = [c for c in audit if c == 'IsRepeatedGuest'
       or not pd.api.types.is_numeric_dtype(x[c])]

# num: List of numerical feature names array/list & whats inside is the codition 
num = [c for c in audit if c not in cat]



# Calculate each feature's missing percentage and number of unique &  non-missing values to assess data completeness, identify constant
# features, and detect high-cardinality categorical features.
stats = pd.DataFrame({
    'Missing_pct': x.isna().mean()*100,
    'Unique': x.nunique()
})



#  Calculate the most frequent value's percentage to identify near-constant features to chec which have a little affect 
stats['Dominant_pct'] = [
    x[c].value_counts(normalize=True, dropna=False).max()*100
    for c in x
]


# 4.4 Variance
stats['Variance'] = x[num].var()



# 4.5 Skewness
stats['Skewness'] = x[num].skew()



# 5. FEATURE ASSOCIATION
# Numerical vs Numerical     -> Spearman correlation
# Categorical vs Categorical -> Cramer's V
# Categorical vs Numerical   -> Correlation ratio (Eta)


# Check If A feature increase does it have relationship of increasing with the other 
# Range: -1 to +1.
spearman = x[num].corr(method='spearman')



# 5.2 Cramer's V
# Range: 0 = no association, 1 = perfect association.
# Check if chosing one categroue is releatd in chocing other categroue or its not possible 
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


# Build a symmetric Cramer's V matrix to identify potential
# redundancy between categorical features without repeated calculations.
association = pd.DataFrame(np.eye(len(cat)), index=cat, columns=cat)
for a, b in combinations(cat, 2):
    association.loc[a, b] = association.loc[b, a] = cramers_v(x[a], x[b])



# Is Changing the strongly a categorical feature is associated with differences in a numerical feature.
# 5.3 Correlation ratio (Eta)
def eta(category, values):
 
    data = pd.DataFrame({'cat': category, 'value': values}).dropna()

    g = data.groupby('cat')['value']

    mean = data['value'].mean()

    total = ((data['value'] - mean)**2).sum()

    between = (g.count() * (g.mean() - mean)**2).sum()

    return np.sqrt(between / total) if total > 0 else np.nan


# Calculate Eta between every categorical and numerical feature
# to identify potential redundancy across different data types.
mixed = pd.DataFrame({
    c: {n: eta(x[c], x[n]) for n in num}
    for c in cat
})




# Identify potential outliers using IQR, the 99.9th percentile, and maximum
# to guide outlier treatment and reduce distortion of distances,
# cluster centers, and feature scaling during clustering..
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


# 7. INITIAL FEATURE SCREENING
# Purpose: Decide which features are suitable for clustering.
# Thresholds are manually selected design choices, not universal
# mathematical rules.


def screen(c):
 
    row = stats.loc[c]

    # 1. Remove manually excluded features.
    if c in exclude:
        return 'Remove', exclude[c]

    # 2. Exclude original features represented by grouping like what we did , same repeated info can take a weight in clustring 
    if c in combine:
        return 'Combine', 'Included in ' + combine[c]

    # 3. More than 50% missing:
    # Too much imputation could create artificial patterns.
    if row.Missing_pct > 50:
        return 'Remove', 'More than 50% missing'

    # 4. # Exclude constant and entirely missing features because they due  provide no useful variation for distinguishing bookings.
    if row.Unique <= 1:
        return 'Remove', 'Constant or all missing'

    # 5. if most of the features are close to each other that why i make it defer
    if row.Dominant_pct > 95:
        return 'Defer', 'Near-constant; test rare segments separately'

    # 6. I defer categorical features with more than 30 unique values 
    # because One-Hot Encoding converts each category into a separate binary column (0 or 1), 
    # increasing dimensionality and computational cost. Features that pass the initial checks become candidates for final selection
    if c in cat and row.Unique > 30:
        return 'Defer', 'High cardinality; requires separate representation'

    # 7. Suitable for the next stage, but not finally selected yet.
    return 'Candidate', 'Passed initial statistical screening'



decisions = {c: screen(c) for c in x}


# Collect features that passed initial screening for redundancy analysis.
candidates = [c for c in x if decisions[c][0] == 'Candidate']


# I prioritize MarketSegment because of its business importance, then features with fewer missing values. 
# I use alphabetical order to break ties and ensure consistent results.
candidates.sort(key=lambda c: (
    c != 'MarketSegment',
    stats.loc[c, 'Missing_pct'],
    c
))
# MarketSegment is important because it captures differences in customer booking behaviour and helps create meaningful, business-oriented clusters.

# selected: List containing the final accepted features.
selected = []


# Greedy feature selection:
# Compare each candidate with previously selected features.
# Results can depend on the order of feature selection.

# Defer highly associated features to reduce redundancy and prevent
# similar information from receiving excessive weight in clustering.

for c in candidates:


    if c in num:
        matrix, limit, method = spearman, .80, 'Spearman'
    else:
        matrix, limit, method = association, .70, "Cramer's V"

    # k: Previously accepted feature name.
    for k in selected:

        if k in matrix.columns:

            value = abs(matrix.loc[c, k])

            if value >= limit:

                # Record why the current feature is redundant.
                # :.3f formats the association to 3 decimal places.
                decisions[c] = 'Defer', f'Redundant with {k}: {method}={value:.3f}'

                # Stop checking after finding one redundant pair.
                break

    # Keep the feature if no redundancy condition was triggered.
    if decisions[c][0] == 'Candidate':
        selected.append(c)
        decisions[c] = 'Keep', 'Passed screening and redundancy checks'




# Prepare two feature sets with and without ADR to evaluate its impact
# on clustering performance while preserving the same grouping anchors.
if 'ADR' in selected:
    decisions['ADR'] = 'Keep', 'Historical recorded rate; compare without ADR'

without_adr = [c for c in selected if c != 'ADR']

if not set(anchors).issubset(without_adr):
    raise ValueError('Grouping anchors changed; review split before modeling.')



# 10. SAVE FEATURE ANALYSIS RESULTS

for c, (decision, reason) in decisions.items():

    row = stats.loc[c]

    stats.loc[c, 'Decision'] = decision

    # Combine the decision reason with supporting statistics.
    stats.loc[c, 'Reason'] = (
        f'{reason}; missing={row.Missing_pct:.2f}%; '
        f'dominant={row.Dominant_pct:.2f}%; unique={int(row.Unique)}'
    )


# to_csv(): Export a DataFrame to a CSV file.

stats.to_csv(OUT / 'feature_analysis.csv', index_label='Feature')

# Numerical-numerical relationships.
spearman.to_csv(OUT / 'spearman_correlation.csv')

# Categorical-categorical relationships.
association.to_csv(OUT / 'categorical_association.csv')

# Categorical-numerical relationships.
mixed.to_csv(OUT / 'mixed_association.csv')

# Numerical outlier statistics.
pd.DataFrame(outliers).to_csv(OUT / 'outlier_analysis.csv', index=False)

# Set A: Final selected features.
pd.DataFrame({'Feature': selected}).to_csv(
    OUT / 'selected_features.csv', index=False
)

# Set B: Alternative features without ADR.
pd.DataFrame({'Feature': without_adr}).to_csv(
    OUT / 'selected_features_no_adr.csv', index=False
)


# ============================================================
# 11. DISPLAY FINAL RESULTS
# ============================================================

print('\nCOMPLETE FEATURE ANALYSIS:')


print(stats[['Missing_pct', 'Unique', 'Dominant_pct', 'Decision', 'Reason']].round(2).to_string())


print('\nSET A:', len(selected), 'features', selected)
print('\nSET B:', len(without_adr), 'features', without_adr)

print('\nFeature analysis completed.')
print('Results saved in:', OUT)