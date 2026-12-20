"""
Shared helper functions used by every page in the Streamlit GUI.

KEY DEFENSE POINT:
The GUI NEVER re-implements ML math or retrains models on startup.
Instead, it imports our real modules from src/ (like prepare_common_data and
adr_preprocessing) and loads our pre-saved .joblib models from artifacts/.
"""

# Built-in Python tools for dates, reading JSON, running terminal commands, and file paths
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

# Data handling and the Streamlit web UI library
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------------
# 1. PROJECT PATHS (so the GUI works no matter what folder you run it from)
# ------------------------------------------------------------------
# ROOT = the main project folder (one level up from app/)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Shortcuts to key project folders and files
DATA = ROOT / "data" / "raw" / "H2.csv"
ART = ROOT / "artifacts"
OUT = ROOT / "outputs"
REG_DIR = ROOT / "src" / "regression"

# Regression files import each other directly (e.g., "import adr_preprocessing"),
# so we add src/regression/ to sys.path so saved ADR .joblib pipelines can load cleanly.
if str(REG_DIR) not in sys.path:
    sys.path.insert(1, str(REG_DIR))

ADR_FINAL = REG_DIR / "outputs" / "ADR_Final"
ADR_DIAG = REG_DIR / "outputs" / "ADR_Diagnostics"
REG_ART = ART / "regression"
CLS_ART = ART / "classification"

# The winning Regression model deployed by default in the GUI
SELECTED_REGRESSION = "ADR_xgboost_Tuned_Pipeline"

# Fixed chronological list of months for dropdown menus and date math
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]

# Custom CSS styling for the blue header banner, cards, colored risk badges, and result boxes
CSS = """
<style>
.block-container {padding-top: 2rem;}
.hero {background: linear-gradient(120deg, #1f3c88 0%, #3a6fd8 60%, #5aa0f0 100%);
       color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0 0 .3rem 0; font-size: 2.0rem;}
.hero p {color: #e8efff; margin: 0; font-size: 1.02rem;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 1rem 1.1rem;
       background: rgba(58,111,216,.04); margin-bottom: .3rem;}
.card h4 {margin: 0 0 .35rem 0; font-size: 1.05rem;}
.card p {margin: 0; font-size: .92rem; opacity: .85;}
.badge {display: inline-block; padding: .35rem .9rem; border-radius: 999px; font-weight: 700;
        font-size: 1.05rem; color: white;}
.low {background: #2e9e5b;} .medium {background: #e0a100;} .high {background: #d0453b;}
.result {border-radius: 14px; padding: 1.1rem 1.3rem; border: 1px solid rgba(128,128,128,.25);
         background: rgba(46,158,91,.06); margin: .6rem 0;}
.result .big {font-size: 1.7rem; font-weight: 800; margin: 0;}
.result .sub {opacity: .8; margin: 0;}
div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); border-radius: 12px;
                             padding: .6rem .8rem; background: rgba(58,111,216,.035);}
</style>
"""


# ------------------------------------------------------------------
# 2. PAGE SETUP & UI BUILDING BLOCKS
# ------------------------------------------------------------------
def page_setup(title, icon="🏨"):
    """Set the page title, apply custom CSS, and draw the sidebar showing which models are ready."""
    st.set_page_config(page_title=f"{title} | H2 Hotel ML", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### 🏨 CSE382 · H2 City Hotel")
        st.caption("Regression · Classification · Clustering · PCA/LDA")
        st.markdown("**Deployed models**")
        # Check disk for saved .joblib files and show a green check or red X for each task
        st.markdown(
            f"{'✅' if (REG_ART / (SELECTED_REGRESSION + '.joblib')).exists() else '❌'} ADR: XGBoost (tuned)\n\n"
            f"{'✅' if any(CLS_ART.glob('*_tuned.joblib')) else '❌'} Cancellation: best F1 classifier\n\n"
            f"{'✅' if any(ART.glob('kmeans_*.joblib')) else '❌'} Segments: K-Means / GMM / DBSCAN"
        )
        st.caption(f"{len(list(ART.rglob('*.joblib')))} saved artifacts in `artifacts/`")


def hero(title, subtitle):
    """Draw the big blue header banner at the top of a page."""
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(title, text):
    """Draw a rounded info card (used for the Home page navigation grid)."""
    st.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def result_box(big, sub=""):
    """Draw a highlighted green box for displaying a final prediction."""
    st.markdown(f'<div class="result"><p class="big">{big}</p><p class="sub">{sub}</p></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------------
# 3. DATA LOADERS (cached so Streamlit doesn't reload H2.csv on every click)
# ------------------------------------------------------------------
@st.cache_data(show_spinner="Loading H2 dataset...")
def load_data():
    """Load H2.csv using our shared prepare_common_data() function (turns 'NULL' into missing)."""
    from src.common.common_preprocessing import prepare_common_data

    df, flags = prepare_common_data(DATA)
    return df, flags


@st.cache_data
def category_options(column):
    """Return a clean, sorted list of unique options for a dropdown menu (e.g., Country, Meal)."""
    df, _ = load_data()
    values = df[column].dropna().astype(str).str.strip().unique().tolist()
    try:
        # Sort numerically if the IDs are numbers (like Agent IDs: 1, 2, 9, 10...)
        values = sorted(values, key=lambda v: float(v))
    except ValueError:
        # Otherwise sort alphabetically (like Country: AUT, BEL, DEU...)
        values = sorted(values)
    return values


def most_frequent(column):
    """Return the most common value in a column to use as a sensible form default."""
    df, _ = load_data()
    return str(df[column].dropna().astype(str).str.strip().mode().iloc[0])


@st.cache_data
def test_rows(task):
    """
    Return the row numbers belonging to the held-out TEST split for Regression or Classification.
    Used by the 'Load a random test booking' button so we test on unseen bookings only.
    """
    if task == "regression":
        split = pd.read_csv(ADR_FINAL / "ADR_Final_Split_Indices.csv")
        return split.loc[split["split"].eq("test"), "row_index"].to_numpy()
    split = pd.read_csv(OUT / "classification" / "split_rows.csv")
    return split.loc[split["split"].eq("test"), "row"].to_numpy()


# ------------------------------------------------------------------
# 4. FILE & ARTIFACT HELPERS (loading .joblib models, CSVs, JSONs, and plots)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading saved artifact...")
def load_joblib(path_str, mtime):
    """Load a saved .joblib model into memory once and reuse it (reloads if file timestamp changes)."""
    import joblib

    return joblib.load(path_str)


def load_artifact(path):
    """Wrapper that passes the file's modified time (mtime) so updated models refresh automatically."""
    path = Path(path)
    return load_joblib(str(path), path.stat().st_mtime)


def read_csv(path, **kwargs):
    """Safely read a CSV file (returns None instead of crashing if the file hasn't been created yet)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception:
        return None


def read_json(path):
    """Safely read a JSON file (returns None if missing or unreadable)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def show_csv(path, caption=None, **kwargs):
    """Display a saved CSV as an interactive table, or show an info message if not generated yet."""
    df = read_csv(path)
    if df is None:
        st.info(f"Not generated yet: `{rel(path)}`")
        return None
    if caption:
        st.markdown(f"**{caption}**")
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    st.caption(f"Source: `{rel(path)}`")
    return df


def show_json(path, caption=None):
    """Display a saved JSON file inside a collapsible viewer."""
    data = read_json(path)
    if data is None:
        st.info(f"Not generated yet: `{rel(path)}`")
        return None
    if caption:
        st.markdown(f"**{caption}**")
    st.json(data, expanded=False)
    st.caption(f"Source: `{rel(path)}`")
    return data


def show_images(paths, cols=2):
    """Display a list of saved .png plot files in a clean multi-column grid."""
    paths = [Path(p) for p in paths if Path(p).exists()]
    if not paths:
        st.info("No figures generated yet.")
        return
    columns = st.columns(cols)
    for i, p in enumerate(paths):
        with columns[i % cols]:
            st.image(str(p), caption=p.name, width="stretch")


def rel(path):
    """Shorten an absolute file path to a clean project-relative path for display."""
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def artifact_table(paths):
    """Show a table of all .joblib model files with their availability and file size in MB."""
    rows = []
    for p in paths:
        p = Path(p)
        rows.append({
            "Artifact": rel(p),
            "Available": "✅" if p.exists() else "❌",
            "Size (MB)": round(p.stat().st_size / 1e6, 2) if p.exists() else None,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ------------------------------------------------------------------
# 5. OPTIONAL BUTTON TO RUN TRAINING/EVALUATION SCRIPTS FROM THE GUI
# ------------------------------------------------------------------
def run_module(module, args=(), key=None, label=None, help_text=None):
    """Draw a button that runs `python -m <module>` in the background and streams live terminal logs."""
    label = label or f"Run `{module}`"
    if st.button(label, key=key or module + " ".join(args), help=help_text):
        cmd = [sys.executable, "-u", "-m", module, *args]
        st.code(" ".join(["python", "-m", module, *args]), language="powershell")
        box = st.empty()
        lines = []
        env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        with st.spinner("Running... (this can take several minutes)"):
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
            )
            # Show the last 40 lines of live output as the script runs
            for line in proc.stdout:
                lines.append(line.rstrip())
                box.code("\n".join(lines[-40:]))
            proc.wait()
        if proc.returncode == 0:
            st.success("Finished successfully. Results and artifacts were refreshed.")
            # Clear Streamlit caches so the UI immediately picks up the newly generated files
            st.cache_data.clear()
            st.cache_resource.clear()
        else:
            st.error(f"Process exited with code {proc.returncode}.")


# ------------------------------------------------------------------
# 6. SHARED BOOKING INPUT FORM (used by Regression & Classification pages)
#    Values are stored in st.session_state so the "Load random test booking"
#    button can auto-fill every box at once.
# ------------------------------------------------------------------
NUMBER_FIELDS = {  # key suffix: (label, H2 column name, min, max, default)
    "d": ("Day of month", "ArrivalDateDayOfMonth", 1, 31, 15),
    "lt": ("Lead time (days)", "LeadTime", 0, 800, 60),
    "wn": ("Weekend nights", "StaysInWeekendNights", 0, 30, 1),
    "wkn": ("Week nights", "StaysInWeekNights", 0, 60, 2),
    "a": ("Adults", "Adults", 0, 10, 2),
    "c": ("Children", "Children", 0, 10, 0),
    "b": ("Babies", "Babies", 0, 10, 0),
    "pc": ("Previous cancellations", "PreviousCancellations", 0, 50, 0),
    "pnc": ("Previous bookings not canceled", "PreviousBookingsNotCanceled", 0, 100, 0),
}
CAT_FIELDS = {  # key suffix: (label, H2 column name, default, allow_missing)
    "meal": ("Meal", "Meal", None, False),
    "country": ("Country", "Country", "PRT", False),
    "ms": ("Market segment", "MarketSegment", "Online TA", False),
    "dc": ("Distribution channel", "DistributionChannel", "TA/TO", False),
    "rrt": ("Reserved room type", "ReservedRoomType", "A", False),
    "agent": ("Agent ID", "Agent", "9", True),
    "ct": ("Customer type", "CustomerType", "Transient", False),
    "dep": ("Deposit type", "DepositType", "No Deposit", False),
}
NONE_LABEL = "(none / NULL)"


def _options(suffix):
    """Get dropdown choices for a categorical field, adding '(none / NULL)' if missing is allowed."""
    _, column, _, allow_missing = CAT_FIELDS[suffix]
    opts = category_options(column)
    return [NONE_LABEL] + opts if allow_missing else opts


def init_form_state(prefix):
    """Set default values for all form inputs the first time a page opens."""
    ss = st.session_state
    ss.setdefault(prefix + "y", 2016)
    ss.setdefault(prefix + "m", "July")
    ss.setdefault(prefix + "rep", "No")
    ss.setdefault(prefix + "adr", 100.0)
    for suffix, (_, _, _, _, default) in NUMBER_FIELDS.items():
        ss.setdefault(prefix + suffix, default)
    for suffix, (_, column, default, _) in CAT_FIELDS.items():
        opts = _options(suffix)
        default = default if default is not None else most_frequent(column)
        ss.setdefault(prefix + suffix, default if default in opts else opts[0])


def load_example(prefix, row_index, task):
    """Auto-fill the form with a real booking from H2.csv (runs before widgets redraw)."""
    df, _ = load_data()
    r = df.loc[int(row_index)]
    ss = st.session_state
    ss[prefix + "y"] = int(r["ArrivalDateYear"])
    ss[prefix + "m"] = str(r["ArrivalDateMonth"]).strip()
    ss[prefix + "rep"] = "Yes" if int(r["IsRepeatedGuest"]) == 1 else "No"
    ss[prefix + "adr"] = float(min(max(r["ADR"], 0.0), 1000.0))
    for suffix, (_, column, lo, hi, _) in NUMBER_FIELDS.items():
        value = r[column]
        value = 0 if pd.isna(value) else int(value)
        ss[prefix + suffix] = int(min(max(value, lo), hi))
    for suffix, (_, column, _, allow_missing) in CAT_FIELDS.items():
        value = r[column]
        opts = _options(suffix)
        if pd.isna(value):
            text = NONE_LABEL if allow_missing else most_frequent(column)
        else:
            text = str(value).strip()
        ss[prefix + suffix] = text if text in opts else opts[0]
    # Remember the real ADR and IsCanceled values so the page can compare Prediction vs Actual
    ss[prefix + "example"] = {
        "row": int(row_index), "task": task,
        "ADR": float(r["ADR"]), "IsCanceled": int(r["IsCanceled"]),
    }


def random_example_button(prefix, task, label="🎲 Load a random booking from the TEST split"):
    """Button that picks an unseen booking from the held-out TEST split and fills the form."""
    rows = test_rows(task)
    seed = st.session_state.get(prefix + "seed", 0)
    row = int(np.random.default_rng(seed).choice(rows))

    def _cb():
        st.session_state[prefix + "seed"] = seed + 1
        load_example(prefix, row, task)

    st.button(label, on_click=_cb, key=prefix + "example_btn",
              help="Fills the form with a real booking the models never trained on, "
                   "so the prediction can be compared with the true value.")
    ex = st.session_state.get(prefix + "example")
    if ex:
        st.caption(f"Form filled from test booking row **{ex['row']}** — edit any field to make it your own.")


def select_cat(label, column, key, default=None):
    """Simple dropdown helper (used by the Clustering page)."""
    options = category_options(column)
    default = default if default is not None else most_frequent(column)
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, key=key)


def booking_from_state(prefix):
    """Read all current form boxes and package them into one dictionary using original H2 column names."""
    ss = st.session_state
    b = {
        "ArrivalDateYear": int(ss[prefix + "y"]),
        "ArrivalDateMonth": ss[prefix + "m"],
        "IsRepeatedGuest": int(ss[prefix + "rep"] == "Yes"),
        "ADR": float(ss[prefix + "adr"]),
    }
    for suffix, (_, column, _, _, _) in NUMBER_FIELDS.items():
        b[column] = int(ss[prefix + suffix])
    for suffix, (_, column, _, _) in CAT_FIELDS.items():
        value = ss[prefix + suffix]
        # Convert '(none / NULL)' back into a real missing value (np.nan) for scikit-learn
        b[column] = np.nan if value == NONE_LABEL else value
    # Automatically calculate ArrivalDateWeekNumber from the chosen year, month, and day
    month_no = MONTHS.index(b["ArrivalDateMonth"]) + 1
    try:
        date = datetime.date(b["ArrivalDateYear"], month_no, b["ArrivalDateDayOfMonth"])
    except ValueError:
        date = datetime.date(b["ArrivalDateYear"], month_no, 28)
    b["ArrivalDateWeekNumber"] = int(date.isocalendar()[1])
    return b


def booking_form(prefix, include_adr=False, include_deposit=False, include_customer_type=True,
                 show_week=False):
    """Draw the full booking input form inside st.form (fields toggle on/off per task)."""
    init_form_state(prefix)

    def num(col, suffix):
        label, _, lo, hi, _ = NUMBER_FIELDS[suffix]
        col.number_input(label, lo, hi, key=prefix + suffix)

    def cat(col, suffix):
        label = CAT_FIELDS[suffix][0]
        col.selectbox(label, _options(suffix), key=prefix + suffix)

    st.markdown("##### 📅 Arrival & stay")
    c1, c2, c3, c4 = st.columns(4)
    c1.selectbox("Arrival year", [2015, 2016, 2017], key=prefix + "y")
    c2.selectbox("Arrival month", MONTHS, key=prefix + "m")
    num(c3, "d")
    num(c4, "lt")
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, suffix in zip((c1, c2, c3, c4, c5), ("wn", "wkn", "a", "c", "b")):
        num(col, suffix)
    if show_week:
        st.caption("Arrival week number is derived from the arrival date.")

    st.markdown("##### 🧾 Booking details")
    c1, c2, c3, c4 = st.columns(4)
    for col, suffix in zip((c1, c2, c3, c4), ("meal", "country", "ms", "dc")):
        cat(col, suffix)
    c1, c2, c3, c4 = st.columns(4)
    cat(c1, "rrt")
    cat(c2, "agent")
    if include_customer_type:
        cat(c3, "ct")
    if include_deposit:
        cat(c4, "dep")

    st.markdown("##### 👤 Guest history" + (" & price" if include_adr else ""))
    c1, c2, c3, c4 = st.columns(4)
    c1.selectbox("Repeated guest?", ["No", "Yes"], key=prefix + "rep")
    num(c2, "pc")
    num(c3, "pnc")
    if include_adr:
        c4.number_input("ADR (average daily rate)", 0.0, 1000.0, step=1.0, key=prefix + "adr")


# ------------------------------------------------------------------
# 7. SHARED PREDICTION & RISK BADGE HELPERS
# ------------------------------------------------------------------
def adr_input_frame(booking):
    """Turn a single booking dict into a 1-row DataFrame matching the exact 19 Regression features."""
    from adr_preprocessing import CATEGORICAL_FEATURES, FEATURES

    X = pd.DataFrame([booking])[FEATURES]
    for column in CATEGORICAL_FEATURES:  # Same missing-value format used during training
        X[column] = X[column].astype(object).where(X[column].notna(), np.nan)
    return X


def predict_adr(booking, pipeline_name=SELECTED_REGRESSION):
    """Load the saved ADR pipeline (.joblib) and predict the nightly rate for one booking."""
    pipe = load_artifact(REG_ART / f"{pipeline_name}.joblib")
    return float(pipe.predict(adr_input_frame(booking))[0])


def risk_badge(prob):
    """Return a colored HTML risk badge based on cancellation probability (<30% Low, <60% Med, >=60% High)."""
    if prob < 0.30:
        return '<span class="badge low">LOW RISK</span>'
    if prob < 0.60:
        return '<span class="badge medium">MEDIUM RISK</span>'
    return '<span class="badge high">HIGH RISK</span>'