"""Employee Salary Intelligence — data-driven Streamlit dashboard."""
from __future__ import annotations

from pathlib import Path
import math
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
TARGET = "annual_salary_usd"
ID_COL = "employee_id"
MODEL_FILE = ROOT / "salary_model.joblib"
NAVY, CARD, BLUE, TEAL, TEXT, MUTED = "#0B1220", "#151F32", "#3B82F6", "#2DD4BF", "#F1F5F9", "#94A3B8"
PLOT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, family="Inter, sans-serif"),
            margin=dict(l=18, r=18, t=35, b=18), hoverlabel=dict(bgcolor=CARD, font_color=TEXT),
            xaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.15)"),
            yaxis=dict(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.15)"))

st.set_page_config(page_title="Employee Salary Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#0B1220;--card:#151F32;--blue:#3B82F6;--teal:#2DD4BF;--text:#F1F5F9;--muted:#94A3B8}
.stApp{background:radial-gradient(ellipse at 12% 0%,rgba(59,130,246,.13),transparent 38%),radial-gradient(ellipse at 90% 8%,rgba(45,212,191,.08),transparent 32%),linear-gradient(145deg,#0B1220 0%,#0D1728 55%,#0B1220 100%);color:var(--text);font-family:'DM Sans',sans-serif}
[data-testid="stHeader"]{background:transparent}.block-container{padding-top:2.1rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#111B2C,#0D1625);border-right:1px solid rgba(148,163,184,.12)}
[data-testid="stSidebar"] *{color:var(--text)}
h1,h2,h3{font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:var(--text)}
.eyebrow{color:var(--teal);font-size:.72rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;margin-bottom:.45rem}
.hero-title{font-family:'Manrope';font-size:2.15rem;font-weight:800;letter-spacing:-.055em;margin:0;color:var(--text)}
.hero-sub{color:var(--muted);font-size:.96rem;margin-top:.45rem;margin-bottom:1.6rem}
.kpi{background:linear-gradient(145deg,rgba(21,31,50,.98),rgba(19,29,47,.9));border:1px solid rgba(148,163,184,.12);border-radius:17px;padding:19px 20px 17px;min-height:124px;box-shadow:0 12px 32px rgba(0,0,0,.17);transition:transform .22s ease,border-color .22s ease}
.kpi:hover{transform:translateY(-3px);border-color:rgba(59,130,246,.4)}.kpi-label{color:var(--muted);font-size:.78rem;font-weight:600;letter-spacing:.025em}.kpi-value{font-family:'Manrope';font-weight:800;font-size:1.6rem;letter-spacing:-.045em;color:var(--text);margin-top:11px}.kpi-note{font-size:.7rem;color:#718096;margin-top:5px}
.section-title{font-family:'Manrope';font-weight:700;font-size:1.15rem;margin:1.3rem 0 .1rem}.section-note{color:var(--muted);font-size:.8rem;margin-bottom:.7rem}
.insight{padding:10px 13px;margin:4px 0 15px;border-left:2px solid var(--teal);background:rgba(45,212,191,.055);border-radius:0 9px 9px 0;color:#C6D4E3;font-size:.82rem;line-height:1.5}
.panel{background:rgba(21,31,50,.62);border:1px solid rgba(148,163,184,.12);border-radius:17px;padding:18px 19px}
div[data-testid="stPlotlyChart"]{background:linear-gradient(145deg,rgba(21,31,50,.74),rgba(16,26,43,.5));border:1px solid rgba(148,163,184,.1);border-radius:16px;padding:9px}
.result{background:radial-gradient(ellipse at top right,rgba(45,212,191,.16),transparent 48%),linear-gradient(145deg,#151F32,#122238);border:1px solid rgba(45,212,191,.26);border-radius:19px;padding:25px 28px;box-shadow:0 20px 55px rgba(0,0,0,.24)}
.result-label{font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;color:var(--teal);font-weight:700}.result-value{font:800 2.5rem 'Manrope';letter-spacing:-.06em;color:var(--text);margin:.3rem 0}.muted{color:var(--muted)}
div.stButton>button{background:linear-gradient(100deg,#3B82F6,#2563EB);border:0;border-radius:10px;color:white;font-weight:700;padding:.65rem 1.2rem;transition:all .2s ease}div.stButton>button:hover{box-shadow:0 7px 22px rgba(59,130,246,.3);transform:translateY(-1px);color:white}
[data-testid="stMetric"]{background:var(--card);border:1px solid rgba(148,163,184,.12);padding:15px;border-radius:13px}[data-testid="stMetricLabel"]{color:var(--muted)}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div,div[data-baseweb="textarea"]>div{background:#111D30;border-color:rgba(148,163,184,.2)}
[data-testid="stDataFrame"]{border:1px solid rgba(148,163,184,.12);border-radius:12px;overflow:hidden}
hr{border-color:rgba(148,163,184,.12)}
@media(max-width:760px){.hero-title{font-size:1.7rem}.kpi{min-height:110px;padding:15px}.kpi-value{font-size:1.32rem}}
</style>
""", unsafe_allow_html=True)


def find_dataset() -> Path | None:
    """Find the notebook's source CSV in the app folder or its data subfolder."""
    candidates = [ROOT / "employee_salary_regression.csv", ROOT / "data" / "employee_salary_regression.csv"]
    return next((p for p in candidates if p.is_file()), None)


@st.cache_data(show_spinner="Loading employee records…")
def load_data(path: str, modified: float) -> pd.DataFrame:
    del modified
    return pd.read_csv(path)


def validate_data(frame: pd.DataFrame) -> list[str]:
    required = {TARGET, "age", "years_experience", "education_level", "job_role", "city_tier", "performance_score", "num_skills", "remote_work"}
    return sorted(required - set(frame.columns))


def train_model(frame: pd.DataFrame):
    features = [c for c in frame.columns if c not in {TARGET, ID_COL}]
    X, y = frame[features].copy(), pd.to_numeric(frame[TARGET], errors="coerce")
    keep = y.notna()
    X, y = X.loc[keep], y.loc[keep]
    if len(X) < 5:
        raise ValueError("At least five rows with a numeric salary target are needed to train and evaluate the model.")
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    prep = ColumnTransformer(transformers)
    pipeline = Pipeline([("preprocess", prep), ("regressor", LinearRegression())])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    metrics = {"R² Score": r2_score(y_test, pred), "Mean Absolute Error": mean_absolute_error(y_test, pred),
               "Mean Squared Error": mean_squared_error(y_test, pred), "Root Mean Squared Error": math.sqrt(mean_squared_error(y_test, pred))}
    comparison = pd.DataFrame({"Actual salary": y_test.to_numpy(), "Predicted salary": pred}, index=y_test.index).sort_index()
    # Fit a second pipeline on all available records for the prediction form; test metrics remain held-out.
    pipeline.fit(X, y)
    bundle = {"model": pipeline, "features": features, "trained_rows": len(X), "target": TARGET}
    return bundle, metrics, comparison


@st.cache_resource(show_spinner="Training the reproducible Linear Regression pipeline…")
def get_model(path: str, modified: float, size: int, frame: pd.DataFrame):
    # The input fingerprint ensures the model is rebuilt when source data changes.
    del path, modified, size
    return train_model(frame)


def usd(value: float, digits: int = 0) -> str:
    return f"${value:,.{digits}f}"


def heading(kicker: str, title: str, subtitle: str):
    st.markdown(f'<div class="eyebrow">{kicker}</div><div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)


def insight(text: str):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def style(fig, height: int = 340):
    fig.update_layout(**PLOT, height=height)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def business_insights(df: pd.DataFrame):
    salary = df[TARGET]
    role = df.groupby("job_role", observed=True)[TARGET].mean().sort_values()
    education = df.groupby("education_level", observed=True)[TARGET].mean().sort_values()
    tier = df.groupby("city_tier", observed=True)[TARGET].mean().sort_values()
    return {
        "salary": f"The middle half of salaries spans {usd(salary.quantile(.25))} to {usd(salary.quantile(.75))} (interquartile range).",
        "role": f"{role.index[-1]} has the highest average salary ({usd(role.iloc[-1])}); {role.index[0]} has the lowest ({usd(role.iloc[0])}).",
        "education": f"{education.index[-1]} records the highest average salary ({usd(education.iloc[-1])}) in this dataset.",
        "tier": f"City tier {tier.index[-1]} has the highest average salary ({usd(tier.iloc[-1])}) across the listed tiers.",
        "experience": f"Experience and salary have a {df['years_experience'].corr(salary):.2f} Pearson correlation in these records.",
        "performance": f"Performance score and salary have a {df['performance_score'].corr(salary):.2f} Pearson correlation in these records.",
    }


def overview(df: pd.DataFrame):
    heading("PEOPLE ANALYTICS  /  OVERVIEW", "Employee salary overview", "A clear view of compensation, experience and workforce composition.")
    a, b, c, d, e, f = st.columns(6)
    with a: kpi("Total employees", f"{len(df):,}", "Employee records in this dataset")
    with b: kpi("Average salary", usd(df[TARGET].mean()), "Annual salary in USD")
    with c: kpi("Highest salary", usd(df[TARGET].max()), "Highest recorded annual salary")
    with d: kpi("Lowest salary", usd(df[TARGET].min()), "Lowest recorded annual salary")
    with e: kpi("Avg. experience", f"{df['years_experience'].mean():.1f} yrs", "Across all employee records")
    with f: kpi("Avg. performance", f"{df['performance_score'].mean():.2f} / 5", "Recorded performance score")

    insights = business_insights(df)
    st.markdown('<div class="section-title">Compensation patterns</div><div class="section-note">Explore the distribution and compare salary across employee attributes.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x=TARGET, nbins=28, color_discrete_sequence=[BLUE], labels={TARGET: "Annual salary (USD)", "count": "Employees"}, title="Salary distribution")
        fig.update_traces(marker_line_color="rgba(241,245,249,.18)", marker_line_width=1, hovertemplate="Salary: $%{x:,.0f}<br>Employees: %{y}<extra></extra>")
        st.plotly_chart(style(fig), use_container_width=True, config={"displayModeBar": True})
        insight(insights["salary"])
    with c2:
        role = df.groupby("job_role", as_index=False, observed=True)[TARGET].mean().sort_values(TARGET)
        fig = px.bar(role, x=TARGET, y="job_role", orientation="h", color=TARGET, color_continuous_scale=[[0, BLUE], [1, TEAL]], labels={TARGET: "Average annual salary (USD)", "job_role": "Job role"}, title="Average salary by job role", hover_data={TARGET: ":$,.0f"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig, max(340, 38 * len(role) + 80)), use_container_width=True)
        insight(insights["role"])
    c1, c2 = st.columns(2)
    with c1:
        edu = df.groupby("education_level", as_index=False, observed=True)[TARGET].mean()
        fig = px.bar(edu, x="education_level", y=TARGET, color="education_level", color_discrete_sequence=[BLUE, TEAL, "#818CF8", "#38BDF8", "#A78BFA"], labels={TARGET: "Average annual salary (USD)", "education_level": "Education level"}, title="Salary by education level", hover_data={TARGET: ":$,.0f"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), use_container_width=True)
        insight(insights["education"])
    with c2:
        tier = df.groupby("city_tier", as_index=False, observed=True)[TARGET].mean().sort_values("city_tier")
        fig = px.bar(tier, x="city_tier", y=TARGET, color=TARGET, color_continuous_scale=[[0, BLUE], [1, TEAL]], labels={TARGET: "Average annual salary (USD)", "city_tier": "City tier"}, title="Salary by city tier", hover_data={TARGET: ":$,.0f"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style(fig), use_container_width=True)
        insight(insights["tier"])
    c1, c2 = st.columns(2)
    with c1:
        fig = px.scatter(df, x="years_experience", y=TARGET, color="job_role", size="performance_score", size_max=12, opacity=.77, labels={"years_experience": "Years of experience", TARGET: "Annual salary (USD)", "job_role": "Job role", "performance_score": "Performance score"}, title="Experience vs salary", hover_data=["education_level", "city_tier", "num_skills"])
        st.plotly_chart(style(fig, 370), use_container_width=True)
        insight(insights["experience"])
    with c2:
        fig = px.scatter(df, x="performance_score", y=TARGET, color="job_role", symbol="remote_work", opacity=.78, labels={"performance_score": "Performance score", TARGET: "Annual salary (USD)", "job_role": "Job role", "remote_work": "Remote work"}, title="Performance score vs salary", hover_data=["years_experience", "education_level", "num_skills"])
        st.plotly_chart(style(fig, 370), use_container_width=True)
        insight(insights["performance"])
    c1, c2 = st.columns(2)
    with c1:
        counts = df["job_role"].value_counts().rename_axis("Job role").reset_index(name="Employees")
        fig = px.pie(counts, names="Job role", values="Employees", hole=.68, color_discrete_sequence=[BLUE, TEAL, "#818CF8", "#38BDF8", "#A78BFA", "#F59E0B", "#F472B6"], title="Employee distribution by job role")
        fig.update_traces(textposition="inside", textinfo="percent", hovertemplate="%{label}<br>Employees: %{value}<br>Share: %{percent}<extra></extra>")
        st.plotly_chart(style(fig, 365), use_container_width=True)
        largest = counts.sort_values("Employees", ascending=False).iloc[0]
        insight(f"{largest['Job role']} is the largest job group with {int(largest['Employees'])} employees ({largest['Employees'] / len(df):.1%} of records).")
    with c2:
        numerical = df.select_dtypes(include=np.number)
        corr = numerical.corr(numeric_only=True)
        fig = px.imshow(corr, color_continuous_scale=[[0, "#2563EB"], [.5, "#17243A"], [1, "#2DD4BF"]], zmin=-1, zmax=1, text_auto=".2f", aspect="auto", title="Correlation heatmap · numerical features", labels=dict(color="Pearson r"))
        st.plotly_chart(style(fig, 365), use_container_width=True)
        pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().abs().sort_values(ascending=False)
        if not pairs.empty:
            pair = pairs.index[0]
            insight(f"The strongest numerical correlation is between {pair[0]} and {pair[1]} (|r| = {pairs.iloc[0]:.2f}). Correlation does not establish cause.")


def predict_page(df: pd.DataFrame, bundle: dict):
    heading("PREDICTIVE ANALYTICS  /  SALARY ESTIMATE", "Estimate an annual salary", "Set the employee profile to receive an estimate from the trained Linear Regression model.")
    model = bundle["model"]
    cols = st.columns(2)
    with cols[0]:
        age = st.number_input("Age", min_value=int(df.age.min()), max_value=int(df.age.max()), value=int(df.age.median()), step=1)
        exp = st.number_input("Years of experience", min_value=float(df.years_experience.min()), max_value=float(df.years_experience.max()), value=float(df.years_experience.median()), step=1.0)
        education = st.selectbox("Education level", sorted(df.education_level.dropna().astype(str).unique()))
        role = st.selectbox("Job role", sorted(df.job_role.dropna().astype(str).unique()))
    with cols[1]:
        tier_vals = sorted(df.city_tier.dropna().unique().tolist())
        tier = st.selectbox("City tier", tier_vals, format_func=lambda x: str(x))
        score = st.slider("Performance score", float(df.performance_score.min()), float(df.performance_score.max()), float(df.performance_score.median()), .1)
        skills = st.number_input("Number of skills", min_value=int(df.num_skills.min()), max_value=int(df.num_skills.max()), value=int(df.num_skills.median()), step=1)
        remote_vals = sorted(df.remote_work.dropna().unique().tolist())
        remote = st.selectbox("Remote work", remote_vals, format_func=lambda x: "Yes" if str(x).lower() in {"1", "true", "yes"} else "No")
    if st.button("✦  Predict salary", use_container_width=True, type="primary"):
        profile = {"age": age, "years_experience": exp, "education_level": education, "job_role": role, "city_tier": tier, "performance_score": score, "num_skills": skills, "remote_work": remote}
        # Preserve any additional source columns by supplying their training median/mode defaults.
        for feature in bundle["features"]:
            if feature not in profile:
                if feature in df.select_dtypes(include=np.number):
                    profile[feature] = df[feature].median()
                else:
                    mode = df[feature].mode(dropna=True)
                    profile[feature] = mode.iloc[0] if not mode.empty else None
        estimate = float(model.predict(pd.DataFrame([profile], columns=bundle["features"]))[0])
        st.session_state["salary_estimate"] = estimate
        st.session_state["salary_profile"] = profile
    if "salary_estimate" in st.session_state:
        st.markdown(f'<div class="result"><div class="result-label">Estimated annual salary · USD</div><div class="result-value">{usd(st.session_state["salary_estimate"], 2)}</div><div class="muted">Model estimate based on the selected profile and the project dataset.</div></div>', unsafe_allow_html=True)
        st.caption("This is an estimated prediction from historical records, not a guaranteed salary offer. Results are most useful for profiles similar to the training data.")


def model_page(metrics: dict, comparison: pd.DataFrame):
    heading("MODEL QUALITY  /  HELD-OUT EVALUATION", "Linear Regression performance", "Metrics are calculated on a held-out 20% test split; preprocessing is fitted on training rows only.")
    a, b, c, d = st.columns(4)
    with a: st.metric("R² Score", f"{metrics['R² Score']:.4f}")
    with b: st.metric("Mean Absolute Error", usd(metrics["Mean Absolute Error"]))
    with c: st.metric("Mean Squared Error", f"{metrics['Mean Squared Error']:,.0f}")
    with d: st.metric("Root Mean Squared Error", usd(metrics["Root Mean Squared Error"]))
    st.markdown('<div class="section-note">R² describes held-out variance explained. MAE and RMSE are in USD; RMSE gives larger misses more weight.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        lo = min(comparison["Actual salary"].min(), comparison["Predicted salary"].min())
        hi = max(comparison["Actual salary"].max(), comparison["Predicted salary"].max())
        fig = px.scatter(comparison, x="Actual salary", y="Predicted salary", opacity=.8, color_discrete_sequence=[TEAL], labels={"Actual salary": "Actual salary (USD)", "Predicted salary": "Predicted salary (USD)"}, title="Actual vs predicted salary", hover_data={"Actual salary": ":$,.2f", "Predicted salary": ":$,.2f"})
        fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=BLUE, dash="dash", width=2))
        st.plotly_chart(style(fig, 390), use_container_width=True)
        insight("Points closer to the diagonal indicate closer agreement between the held-out actual and predicted salaries.")
    with c2:
        err = comparison.assign(Error=comparison["Predicted salary"] - comparison["Actual salary"])
        fig = px.histogram(err, x="Error", nbins=24, color_discrete_sequence=[BLUE], labels={"Error": "Prediction error (USD)", "count": "Employees"}, title="Prediction error distribution")
        fig.add_vline(x=0, line_dash="dash", line_color=TEAL, line_width=2)
        fig.update_traces(hovertemplate="Error: $%{x:,.0f}<br>Employees: %{y}<extra></extra>")
        st.plotly_chart(style(fig, 390), use_container_width=True)
        median_error = err.Error.median()
        insight(f"Median signed prediction error is {usd(median_error)}; positive values indicate overprediction and negative values underprediction.")
    st.caption("Evaluation uses the reproducible 80/20 train-test split with random_state=42. The final prediction model is then refit on all valid labeled rows.")


def explorer(df: pd.DataFrame):
    heading("DATA  /  EXPLORER", "Explore employee records", "Filter the source dataset, inspect its structure, and choose the columns you need.")
    a, b, c = st.columns(3)
    with a: st.metric("Rows", f"{len(df):,}")
    with b: st.metric("Columns", f"{len(df.columns)}")
    with c: st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    with st.expander("Column types and missing values", expanded=False):
        info = pd.DataFrame({"Column": df.columns, "Data type": [str(x) for x in df.dtypes], "Missing values": df.isna().sum().values, "Missing %": (df.isna().mean().values * 100).round(2)})
        st.dataframe(info, use_container_width=True, hide_index=True)
    st.markdown('<div class="section-title">Filter records</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    roles = sorted(df.job_role.dropna().astype(str).unique())
    edus = sorted(df.education_level.dropna().astype(str).unique())
    with f1: selected_roles = st.multiselect("Job role", roles, default=roles)
    with f2: selected_education = st.multiselect("Education level", edus, default=edus)
    with f3:
        tier_options = sorted(df.city_tier.dropna().unique().tolist())
        selected_tiers = st.multiselect("City tier", tier_options, default=tier_options, format_func=str)
    q = st.text_input("Search all visible text", placeholder="Search employee ID, role, education…")
    filtered = df[df.job_role.astype(str).isin(selected_roles) & df.education_level.astype(str).isin(selected_education) & df.city_tier.isin(selected_tiers)]
    if q.strip():
        mask = filtered.astype(str).apply(lambda col: col.str.contains(q.strip(), case=False, na=False)).any(axis=1)
        filtered = filtered.loc[mask]
    visible = st.multiselect("Visible columns", df.columns.tolist(), default=df.columns.tolist())
    st.caption(f"Showing {len(filtered):,} of {len(df):,} employee records")
    st.dataframe(filtered[visible], use_container_width=True, hide_index=True, height=500)


def main():
    with st.sidebar:
        st.markdown(f'<div style="font:800 1.14rem Manrope;color:{TEXT};letter-spacing:-.04em">◈  PEOPLE<span style="color:{TEAL}">PULSE</span></div><div style="font-size:.72rem;color:{MUTED};margin:.35rem 0 1.4rem">EMPLOYEE INTELLIGENCE</div>', unsafe_allow_html=True)
        page = st.radio("Workspace", ["Overview", "Salary Prediction", "Model Performance", "Dataset Explorer"], label_visibility="collapsed")
        st.markdown("---")
        st.markdown(f'<div style="font-size:.7rem;color:{MUTED};line-height:1.65">LINEAR REGRESSION<br>80 / 20 HOLDOUT · RANDOM STATE 42<br>ANNUAL SALARY · USD</div>', unsafe_allow_html=True)

    csv_path = find_dataset()
    if csv_path is None:
        st.markdown('<div class="eyebrow">DATA SOURCE REQUIRED</div><div class="hero-title">Add the original employee dataset</div>', unsafe_allow_html=True)
        st.error("The notebook references `employee_salary_regression.csv`, but that CSV is not present in this project folder. The notebook output only includes abbreviated previews, so it cannot be used as a replacement for the original records.")
        st.markdown("Place the original CSV in either location, then restart or refresh the dashboard:")
        st.code("employee_salary_regression.csv\n# or\ndata/employee_salary_regression.csv", language="text")
        st.caption("Expected target: `annual_salary_usd`. The dashboard validates the required input columns before training.")
        return
    try:
        df = load_data(str(csv_path), csv_path.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not read {csv_path.name}: {exc}")
        return
    missing = validate_data(df)
    if missing:
        st.error("The dataset is missing required notebook feature columns: " + ", ".join(missing))
        st.caption(f"Found columns: {', '.join(map(str, df.columns))}")
        return
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).copy()
    if df.empty:
        st.error(f"No numeric values were found in `{TARGET}`.")
        return
    try:
        bundle, metrics, comparison = get_model(str(csv_path), csv_path.stat().st_mtime, csv_path.stat().st_size, df)
        # Save a portable artifact with the full-data model and feature schema.
        joblib.dump(bundle, MODEL_FILE)
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        return
    if page == "Overview": overview(df)
    elif page == "Salary Prediction": predict_page(df, bundle)
    elif page == "Model Performance": model_page(metrics, comparison)
    else: explorer(df)
    with st.sidebar:
        st.markdown("---")
        st.caption(f"Source · {csv_path.name}\n\n{len(df):,} valid salary records · model refreshed from source")


if __name__ == "__main__":
    main()
