
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
 
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
 
 
# Always load files relative to this app.py file.
# This makes the app work both locally and on Streamlit Cloud.
BASE_DIR = Path(__file__).resolve().parent
 
# =========================================================
# PAGE SETTINGS
# =========================================================
st.set_page_config(
    page_title="NYC PM2.5 Predictive Dashboard",
    page_icon="🌆",
    layout="wide"
)
 
page = st.sidebar.selectbox(
    "Select Page",
    ["Background", "Visualizations", "Prediction"]
)
 
 
# =========================================================
# CONSTANTS + HELPERS
# =========================================================
FEATURES = [
    "Previous-Day AQI",
    "Traffic Volume",
    "Daily Avg Dew Point (°C)"
]
 
TARGET = "PM2.5 AQI Value"
 
BASELINE_NAME = "Baseline (today = yesterday)"
LINEAR_NAME = "Linear Regression"
FOREST_NAME = "Random Forest"
 
CATEGORY_ORDER = [
    "Good",
    "Moderate",
    "Unhealthy for Sensitive Groups",
    "Unhealthy",
    "Very Unhealthy",
    "Hazardous"
]
 
 
def aqi_category(value):
    if value <= 50:
        return "Good"
    elif value <= 100:
        return "Moderate"
    elif value <= 150:
        return "Unhealthy for Sensitive Groups"
    elif value <= 200:
        return "Unhealthy"
    elif value <= 300:
        return "Very Unhealthy"
    return "Hazardous"
 
 
def describe_corr(r):
    """Turn a correlation into plain words so the text always matches the number."""
    a = abs(r)
    if a < 0.10:
        return "almost no linear relationship"
    if a < 0.30:
        strength = "a weak"
    elif a < 0.50:
        strength = "a moderate"
    else:
        strength = "a strong"
    direction = "positive" if r > 0 else "negative"
    return f"{strength} {direction} relationship"
 
 
def show_hero():
    hero_html = """
<div style="padding:42px 46px; border-radius:8px; background:linear-gradient(120deg,#102a43,#486581); color:white; margin-bottom:28px;">
    <div style="font-size:18px; margin-bottom:10px;">NYC AIR QUALITY</div>
    <div style="font-size:42px; font-weight:700; line-height:1.15;">NYC PM2.5 Predictive Dashboard</div>
    <div style="font-size:19px; margin-top:14px;">Traffic • Weather • Recent Air Quality</div>
</div>
"""
    st.markdown(hero_html, unsafe_allow_html=True)
 
 
# =========================================================
# LOAD + PREP DATA
# =========================================================
@st.cache_data
def load_data():
    # Air quality
    aqi = pd.read_csv(BASE_DIR / "ad_aqi_tracker_data.csv")
    aqi["Date"] = pd.to_datetime(aqi["Date"])
    aqi = aqi.sort_values("Date").reset_index(drop=True)
 
    # Previous-day AQI is a derived predictor from the AQI dataset.
    # It is only kept when the previous row really is the previous calendar day,
    # so a gap in the data never pairs a day with the wrong "yesterday".
    aqi["Previous-Day AQI"] = (
        aqi["PM2.5 AQI Value"]
        .shift(1)
        .where(aqi["Date"].diff().dt.days == 1)
    )
 
    # Traffic
    traffic = pd.read_csv(BASE_DIR / "Automated_Traffic_Volume_Counts_20261005.csv")
    traffic["Date"] = pd.to_datetime(
        dict(
            year=traffic["Yr"],
            month=traffic["M"],
            day=traffic["D"]
        )
    )
    traffic["Traffic Volume"] = (
        traffic["sum_vol"]
        .astype(str)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
 
    # One row per date, so the merge below can never duplicate days.
    # "Traffic Records" counts how many raw rows fed each daily total.
    traffic_daily = (
        traffic
        .groupby("Date", as_index=False)
        .agg(
            **{
                "Traffic Volume": ("Traffic Volume", "sum"),
                "Traffic Records": ("Traffic Volume", "size")
            }
        )
    )
 
    # Weather
    weather = pd.read_csv(
        BASE_DIR / "open-meteo-40.74N74.04W51m.csv",
        skiprows=3
    )
    weather["time"] = pd.to_datetime(weather["time"])
    weather["Date"] = weather["time"].dt.normalize()
 
    weather_daily = (
        weather
        .groupby("Date", as_index=False)["dew_point_2m (°C)"]
        .mean()
        .rename(
            columns={
                "dew_point_2m (°C)": "Daily Avg Dew Point (°C)"
            }
        )
    )
 
    # Combined daily modeling dataset
    merged = (
        aqi[
            [
                "Date",
                "PM2.5 AQI Value",
                "Previous-Day AQI"
            ]
        ]
        .merge(
            traffic_daily[["Date", "Traffic Volume"]],
            on="Date",
            how="inner"
        )
        .merge(
            weather_daily,
            on="Date",
            how="inner"
        )
        .dropna()
        .sort_values("Date")
        .reset_index(drop=True)
    )
 
    return aqi, traffic_daily, weather, weather_daily, merged
 
 
aqi, traffic_daily, weather, weather_daily, merged = load_data()
 
 
# =========================================================
# MODELS
# =========================================================
def make_forest():
    # Small, shallow forest: simple on purpose, and less likely to memorize noise.
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=4,
        min_samples_leaf=5,
        random_state=42
    )
 
 
def score_row(name, y_true, y_pred):
    return {
        "Model": name,
        "R²": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred)))
    }
 
 
@st.cache_resource
def train_models(data):
    X = data[FEATURES]
    y = data[TARGET]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
 
    linear = LinearRegression().fit(X_train, y_train)
    forest = make_forest().fit(X_train, y_train)
 
    models = {
        LINEAR_NAME: linear,
        FOREST_NAME: forest
    }
 
    # Predictions on the same test set for every model
    preds = {
        BASELINE_NAME: X_test["Previous-Day AQI"].to_numpy(),
        LINEAR_NAME: linear.predict(X_test),
        FOREST_NAME: forest.predict(X_test)
    }
 
    metrics = pd.DataFrame(
        [score_row(name, y_test, p) for name, p in preds.items()]
    ).set_index("Model")
 
    # Robustness check: train on the first 80% of dates, test on the last 20%
    split = int(len(data) * 0.8)
    train_c = data.iloc[:split]
    test_c = data.iloc[split:]
 
    linear_c = LinearRegression().fit(train_c[FEATURES], train_c[TARGET])
    forest_c = make_forest().fit(train_c[FEATURES], train_c[TARGET])
 
    chrono_preds = {
        BASELINE_NAME: test_c["Previous-Day AQI"].to_numpy(),
        LINEAR_NAME: linear_c.predict(test_c[FEATURES]),
        FOREST_NAME: forest_c.predict(test_c[FEATURES])
    }
 
    chrono = pd.DataFrame(
        [score_row(name, test_c[TARGET], p) for name, p in chrono_preds.items()]
    ).set_index("Model")
 
    # Standardized coefficients for fair driver comparison (linear model)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
 
    X_train_scaled = x_scaler.fit_transform(X_train)
    y_train_scaled = y_scaler.fit_transform(
        y_train.to_numpy().reshape(-1, 1)
    ).ravel()
 
    standardized_model = LinearRegression()
    standardized_model.fit(X_train_scaled, y_train_scaled)
 
    standardized_coefs = pd.DataFrame(
        {
            "Variable": FEATURES,
            "Standardized Coefficient": standardized_model.coef_
        }
    )
 
    # Feature importance (random forest)
    forest_importance = pd.DataFrame(
        {
            "Variable": FEATURES,
            "Importance": forest.feature_importances_
        }
    )
 
    return {
        "models": models,
        "X_test": X_test,
        "y_test": y_test,
        "preds": preds,
        "metrics": metrics,
        "chrono": chrono,
        "standardized_coefs": standardized_coefs,
        "forest_importance": forest_importance
    }
 
 
results = train_models(merged)
 
models = results["models"]
X_test = results["X_test"]
y_test = results["y_test"]
preds = results["preds"]
metrics_df = results["metrics"]
chrono_df = results["chrono"]
standardized_coefs = results["standardized_coefs"]
forest_importance = results["forest_importance"]
 
 
# =========================================================
# BACKGROUND PAGE
# =========================================================
if page == "Background":
    show_hero()
 
    st.header("🎯 Why PM2.5 Matters")
 
    # TODO: add a citation for these health and cost figures (e.g., the report
    # they came from) in the Sources list below before presenting.
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Deaths per year in NYC", "2,000")
    s2.metric("ER visits + hospitalizations / yr", "5,150")
    s3.metric("Share of all NYC deaths", "1 in 25")
    s4.metric("Annual economic burden", "$15–18B")
 
    st.write(
        """
        PM2.5 are fine particles smaller than 1/30th the width of a human hair.
        That is small enough to slip past the body's natural filters in the nose
        and throat, so they can be breathed deep into the lungs and into the
        bloodstream.
 
        In NYC, PM2.5 contributes to about 2,000 deaths a year, which is more than
        homicides and motor vehicle deaths combined. Even short-term exposure can
        trigger asthma attacks serious enough to need an emergency room visit, and
        it is linked to stroke, lung disease, reduced lung function, cancer, and
        cardiovascular disease. The estimated cost in healthcare and lost lives is
        between \\$15 billion and \\$18 billion every year.
        """
    )
 
    st.header("🧩 Business Case")
 
    st.write(
        """
        PM2.5 air quality can change from day to day. This project tests whether
        recent air quality, traffic volume, and weather can be used to estimate
        daily PM2.5 Air Quality Index (AQI) in New York City.
        """
    )
 
    st.markdown(
        """
        **Problem:** Higher-AQI days create greater health risk and need closer monitoring.  
        **Objective:** Estimate daily PM2.5 AQI with two simple models (linear regression and a random forest) and see which one is strongest.  
        **Use case:** Provide a quick screening estimate, and a predicted AQI category, that can flag days that may deserve closer attention.
        """
    )
 
    st.header("📁 Dataset")
 
    st.write(
        """
        The app combines three 2024 data sources. Traffic counts are added up into
        one daily total, hourly weather observations are converted to daily
        averages, and all sources are joined by date. `Previous-Day AQI` is created
        from the air-quality data as an additional predictor for the next day's AQI.
        """
    )
 
    c1, c2, c3 = st.columns(3)
    c1.metric("Air-quality data", f"{len(aqi):,} days")
    c2.metric("Traffic data", f"{len(traffic_daily):,} days")
    c3.metric("Weather data", f"{len(weather):,} hourly rows")
 
    st.write("A preview of the final modeling dataset is shown below:")
 
    preview = merged.head(6).copy()
    preview["Date"] = preview["Date"].dt.strftime("%Y-%m-%d")
    preview["Traffic Volume"] = preview["Traffic Volume"].map(
        lambda x: f"{x:,.0f}"
    )
    preview["Daily Avg Dew Point (°C)"] = (
        preview["Daily Avg Dew Point (°C)"].round(2)
    )
 
    st.dataframe(
        preview,
        use_container_width=True,
        hide_index=True
    )
 
    st.write(
        f"""
        The final modeling dataset contains **{len(merged)} matched daily observations**.
        """
    )
 
    st.markdown(
        """
        **Target:** `PM2.5 AQI Value`  
        **Predictors:** `Previous-Day AQI`, `Traffic Volume`, `Daily Avg Dew Point (°C)`
        """
    )
 
    st.subheader("Sources")
 
    st.markdown(
        """
        - [EPA Air Quality System (AQS)](https://www.epa.gov/aqs)
        - [NYC DOT Automated Traffic Volume Counts](https://data.cityofnewyork.us/d/7ym2-wayt)
        - [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
        """
    )
 
    st.caption(
        "This is a classroom model for the midterm project, not an official air-quality forecast."
    )
 
 
# =========================================================
# VISUALIZATIONS PAGE
# =========================================================
elif page == "Visualizations":
    st.title("📊 NYC PM2.5 Data Visualization")
 
    st.write(
        """
        These visuals show the main patterns in the data and identify which
        variables have the strongest linear relationship with daily PM2.5 AQI.
        """
    )
 
    avg_aqi = aqi[TARGET].mean()
    max_aqi = aqi[TARGET].max()
    max_date = aqi.loc[
        aqi[TARGET].idxmax(),
        "Date"
    ].strftime("%b %d, %Y")
 
    previous_corr = merged[TARGET].corr(
        merged["Previous-Day AQI"]
    )
    traffic_corr = merged[TARGET].corr(
        merged["Traffic Volume"]
    )
    dew_corr = merged[TARGET].corr(
        merged["Daily Avg Dew Point (°C)"]
    )
 
    all_corrs = {
        "Previous-Day AQI": previous_corr,
        "Traffic Volume": traffic_corr,
        "Daily Avg Dew Point (°C)": dew_corr
    }
    strongest_var = max(all_corrs, key=lambda k: abs(all_corrs[k]))
 
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matched observations", f"{len(merged)} days")
    m2.metric("Average PM2.5 AQI", f"{avg_aqi:.1f}")
    m3.metric("Highest PM2.5 AQI", f"{max_aqi}")
    m4.metric("Peak date", max_date)
 
    st.divider()
 
    # AQI OVER TIME
    st.header("PM2.5 AQI Across 2024")
 
    aqi_plot = aqi.sort_values("Date").copy()
    aqi_plot["7-Day Average"] = (
        aqi_plot[TARGET]
        .rolling(7, min_periods=1)
        .mean()
    )
 
    fig1, ax1 = plt.subplots(figsize=(11, 4.5))
 
    ax1.plot(
        aqi_plot["Date"],
        aqi_plot[TARGET],
        alpha=0.45,
        label="Daily AQI"
    )
    ax1.plot(
        aqi_plot["Date"],
        aqi_plot["7-Day Average"],
        linewidth=2,
        label="7-day average"
    )
 
    ax1.set_title("Daily PM2.5 AQI in New York City")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("PM2.5 AQI")
    ax1.legend()
    fig1.autofmt_xdate()
    fig1.tight_layout()
 
    st.pyplot(fig1)
    plt.close(fig1)
 
    st.write(
        f"""
        **Insight:** AQI changes substantially across the year. The highest daily
        value is **{max_aqi}** on **{max_date}**, compared with a full-year average
        of **{avg_aqi:.1f}**.
        """
    )
 
    st.divider()
 
    # AQI CATEGORIES
    st.header("How Many Days Fall in Each AQI Category?")
 
    cat_counts = (
        aqi[TARGET]
        .map(aqi_category)
        .value_counts()
        .reindex(CATEGORY_ORDER)
        .fillna(0)
        .astype(int)
    )
    cat_counts = cat_counts[cat_counts > 0]
 
    fig_cat, ax_cat = plt.subplots(figsize=(9, 4))
    bars = ax_cat.bar(cat_counts.index, cat_counts.values)
    ax_cat.bar_label(bars)
    ax_cat.set_title("Days per AQI Category in 2024")
    ax_cat.set_xlabel("AQI category")
    ax_cat.set_ylabel("Number of days")
    plt.setp(ax_cat.get_xticklabels(), rotation=15, ha="right")
    fig_cat.tight_layout()
 
    st.pyplot(fig_cat)
    plt.close(fig_cat)
 
    top_cat = cat_counts.idxmax()
    top_share = cat_counts.max() / cat_counts.sum()
 
    st.write(
        f"""
        **Insight:** **{top_cat}** is the most common category, covering
        **{top_share:.0%}** of days. The rarer, higher categories are the days the
        model most needs to catch, and also the hardest ones for it to learn from.
        """
    )
 
    st.divider()
 
    # PREDICTOR RELATIONSHIPS
    st.header("Predictor Relationships")
 
    tab1, tab2, tab3 = st.tabs(
        ["Previous-Day AQI", "Traffic Volume", "Dew Point"]
    )
 
    with tab1:
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        sns.regplot(
            data=merged,
            x="Previous-Day AQI",
            y=TARGET,
            scatter_kws={"alpha": 0.55},
            line_kws={"linewidth": 2},
            ax=ax2
        )
        ax2.set_title("Previous-Day AQI vs. Today's PM2.5 AQI")
        ax2.set_xlabel("Previous-Day AQI")
        ax2.set_ylabel("Today's PM2.5 AQI")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)
 
        persistence_note = (
            " Air-quality conditions tend to persist from one day to the next."
            if previous_corr >= 0.5
            else ""
        )
 
        st.write(
            f"""
            **Insight:** Previous-day AQI has {describe_corr(previous_corr)} with
            today's AQI (**r = {previous_corr:.2f}**).{persistence_note}
            """
        )
 
    with tab2:
        traffic_limit = merged["Traffic Volume"].quantile(0.95)
        traffic_plot = merged[
            merged["Traffic Volume"] <= traffic_limit
        ].copy()
 
        traffic_corr_display = traffic_plot[TARGET].corr(
            traffic_plot["Traffic Volume"]
        )
 
        fig3, ax3 = plt.subplots(figsize=(9, 5))
        sns.regplot(
            data=traffic_plot,
            x="Traffic Volume",
            y=TARGET,
            scatter_kws={"alpha": 0.55},
            line_kws={"linewidth": 2},
            ax=ax3
        )
        ax3.set_title("Daily Traffic Volume vs. PM2.5 AQI")
        ax3.set_xlabel("Traffic Volume")
        ax3.set_ylabel("PM2.5 AQI")
        fig3.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)
 
        st.caption(
            "The highest 5% of traffic-volume observations are excluded from this chart only so the main pattern is easier to see."
        )
 
        st.write(
            f"""
            **Insight:** In the typical range, traffic volume has
            {describe_corr(traffic_corr_display)} with PM2.5 AQI
            (**r = {traffic_corr_display:.2f}**; **r = {traffic_corr:.2f}** using all days).
            """
        )
 
        records = traffic_daily["Traffic Records"]
        st.caption(
            f"Each daily traffic total adds up between {records.min():,} and "
            f"{records.max():,} raw count records. When coverage changes from day "
            "to day, the total partly reflects how many counters reported, not only "
            "how many vehicles drove. That can hide a real traffic effect."
        )
 
    with tab3:
        fig4, ax4 = plt.subplots(figsize=(9, 5))
        sns.regplot(
            data=merged,
            x="Daily Avg Dew Point (°C)",
            y=TARGET,
            scatter_kws={"alpha": 0.55},
            line_kws={"linewidth": 2},
            ax=ax4
        )
        ax4.set_title("Daily Average Dew Point vs. PM2.5 AQI")
        ax4.set_xlabel("Daily Average Dew Point (°C)")
        ax4.set_ylabel("PM2.5 AQI")
        fig4.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)
 
        st.write(
            f"""
            **Insight:** Dew point has {describe_corr(dew_corr)} with PM2.5 AQI
            (**r = {dew_corr:.2f}**).
            """
        )
 
    st.divider()
 
    st.header("Correlation Summary")
 
    correlation_data = merged[
        [
            TARGET,
            "Previous-Day AQI",
            "Traffic Volume",
            "Daily Avg Dew Point (°C)"
        ]
    ].corr()
 
    fig5, ax5 = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(
        correlation_data,
        annot=True,
        fmt=".2f",
        vmin=-1,
        vmax=1,
        ax=ax5
    )
    ax5.set_title("Correlation Matrix")
    fig5.tight_layout()
 
    st.pyplot(fig5)
    plt.close(fig5)
 
    st.info(
        f"Key finding: **{strongest_var}** has the strongest direct relationship "
        f"with daily AQI (r = {all_corrs[strongest_var]:.2f}). The other variables "
        "have weaker direct relationships on their own."
    )
 
 
# =========================================================
# PREDICTION PAGE
# =========================================================
elif page == "Prediction":
    st.title("📈 PM2.5 AQI Prediction")
 
    st.write(
        """
        Two simple models estimate today's PM2.5 AQI from yesterday's AQI, traffic
        volume, and daily average dew point: **linear regression** and a
        **random forest**. Pick one below to drive the live prediction and the
        charts on this page.
        """
    )
 
    model_choice = st.radio(
        "Model",
        [LINEAR_NAME, FOREST_NAME],
        horizontal=True
    )
    active_model = models[model_choice]
 
    # INPUTS
    st.header("Make a Prediction")
 
    i1, i2, i3 = st.columns(3)
 
    with i1:
        previous_aqi_input = st.slider(
            "Previous-Day AQI",
            min_value=int(merged["Previous-Day AQI"].min()),
            max_value=int(merged["Previous-Day AQI"].max()),
            value=int(merged["Previous-Day AQI"].median()),
            step=1
        )
 
    with i2:
        traffic_input = st.slider(
            "Traffic Volume",
            min_value=int(merged["Traffic Volume"].min()),
            max_value=int(merged["Traffic Volume"].quantile(0.95)),
            value=int(merged["Traffic Volume"].median()),
            step=500
        )
 
    with i3:
        dew_input = st.slider(
            "Daily Avg Dew Point (°C)",
            min_value=float(
                round(merged["Daily Avg Dew Point (°C)"].min(), 1)
            ),
            max_value=float(
                round(merged["Daily Avg Dew Point (°C)"].max(), 1)
            ),
            value=float(
                round(merged["Daily Avg Dew Point (°C)"].median(), 1)
            ),
            step=0.5
        )
 
    user_input = pd.DataFrame(
        {
            "Previous-Day AQI": [previous_aqi_input],
            "Traffic Volume": [traffic_input],
            "Daily Avg Dew Point (°C)": [dew_input]
        }
    )
 
    predicted_aqi = float(active_model.predict(user_input)[0])
    predicted_aqi = max(predicted_aqi, 0)
    predicted_category = aqi_category(predicted_aqi)
 
    p1, p2 = st.columns(2)
    p1.metric("Predicted PM2.5 AQI", f"{predicted_aqi:.1f}")
    p2.metric("Predicted AQI Category", predicted_category)
 
    st.info(
        "Use case: this gives a quick daily estimate from information that is already known or can be observed. It can flag a day for closer air-quality monitoring."
    )
 
    st.divider()
 
    # MODEL PERFORMANCE
    st.header("Model Performance: Which Model Is Strongest?")
 
    st.dataframe(
        metrics_df.round(2),
        use_container_width=True
    )
 
    st.caption(
        "All models are scored on the same test days: an 80% training / 20% test split with random_state=42. "
        "The baseline simply predicts that today's AQI equals yesterday's."
    )
 
    best_model = metrics_df["R²"].idxmax()
    best_r2 = metrics_df.loc[best_model, "R²"]
    best_mae = metrics_df.loc[best_model, "MAE"]
 
    if best_model == BASELINE_NAME:
        st.warning(
            f"The simple baseline scores highest (R² = {best_r2:.2f}). "
            "Traffic and dew point did not add useful information beyond yesterday's AQI in this test."
        )
    else:
        st.success(
            f"Strongest model: **{best_model}** (R² = {best_r2:.2f}, MAE = {best_mae:.1f} AQI)."
        )
 
    base_r2 = metrics_df.loc[BASELINE_NAME, "R²"]
    active_r2 = metrics_df.loc[model_choice, "R²"]
    delta = active_r2 - base_r2
 
    if abs(delta) < 0.02:
        verdict = "barely changes the result, so traffic and dew point add little beyond yesterday's AQI."
    elif delta > 0:
        verdict = "improves the result, so traffic and dew point add some useful information."
    else:
        verdict = "does worse than the baseline on these test days."
 
    st.write(
        f"""
        **Does it beat "tomorrow looks like today"?** The baseline R² is
        **{base_r2:.2f}** and {model_choice} scores **{active_r2:.2f}**
        (difference {delta:+.2f}). Using the extra variables {verdict}
        """
    )
 
    st.write(
        """
        **R²** shows how much variation in AQI the model explains.
        **MAE** is the average absolute prediction error.
        **RMSE** gives more weight to larger prediction errors.
        """
    )
 
    with st.expander("Robustness check: train on early dates, test on later dates"):
        st.write(
            """
            The main split above is random. Because air quality is a time series, a
            stricter test trains on the first 80% of dates and tests on the last 20%.
            """
        )
        st.dataframe(
            chrono_df.round(2),
            use_container_width=True
        )
 
    st.divider()
 
    # ACTUAL VS PREDICTED
    st.header("Actual vs. Predicted AQI")
 
    active_preds = preds[model_choice]
 
    comparison = pd.DataFrame(
        {
            "Date": merged.loc[X_test.index, "Date"].values,
            "Actual AQI": y_test.values,
            "Predicted AQI": active_preds
        }
    ).sort_values("Date")
 
    fig6, ax6 = plt.subplots(figsize=(10, 5))
 
    ax6.plot(
        comparison["Date"],
        comparison["Actual AQI"],
        marker="o",
        linewidth=2,
        label="Actual AQI"
    )
    ax6.plot(
        comparison["Date"],
        comparison["Predicted AQI"],
        marker="o",
        linewidth=2,
        label="Predicted AQI"
    )
 
    ax6.set_title(f"Test Set: Actual vs. Predicted PM2.5 AQI ({model_choice})")
    ax6.set_xlabel("Date")
    ax6.set_ylabel("PM2.5 AQI")
    ax6.legend()
    fig6.autofmt_xdate()
    fig6.tight_layout()
 
    st.pyplot(fig6)
    plt.close(fig6)
 
    st.write(
        f"""
        **Insight:** {model_choice} explains about **{active_r2:.0%}** of the
        day-to-day variation in AQI on the test days, with an average error of
        **{metrics_df.loc[model_choice, 'MAE']:.1f} AQI points**. It follows the
        general movement but still misses many sharp daily changes. It works as a
        baseline estimate, not a complete air-quality forecasting system.
        """
    )
 
    st.divider()
 
    # AQI CATEGORY ACCURACY
    st.header("Which AQI Category Does the Model Get Right?")
 
    st.write(
        """
        The AQI is reported in categories (Good, Moderate, and so on). Here each
        model's predicted AQI is converted to a category and compared with the
        actual category on the test days. **Recall** below is the share of days in
        that category the model labeled correctly.
        """
    )
 
    actual_cat = y_test.map(aqi_category).to_numpy()
 
    cat_rows = []
    for category in CATEGORY_ORDER:
        mask = actual_cat == category
        n_days = int(mask.sum())
        if n_days == 0:
            continue
        row = {"Category": category, "Test days": n_days}
        for name in [LINEAR_NAME, FOREST_NAME]:
            pred_cat = pd.Series(np.clip(preds[name], 0, None)).map(aqi_category).to_numpy()
            row[f"{name} recall"] = float((pred_cat[mask] == category).mean())
        cat_rows.append(row)
 
    cat_table = pd.DataFrame(cat_rows)
 
    overall_accuracy = {
        name: float(
            (
                pd.Series(np.clip(preds[name], 0, None)).map(aqi_category).to_numpy()
                == actual_cat
            ).mean()
        )
        for name in [LINEAR_NAME, FOREST_NAME]
    }
 
    a1, a2 = st.columns(2)
    a1.metric(f"{LINEAR_NAME}: category accuracy", f"{overall_accuracy[LINEAR_NAME]:.0%}")
    a2.metric(f"{FOREST_NAME}: category accuracy", f"{overall_accuracy[FOREST_NAME]:.0%}")
 
    display_table = cat_table.copy()
    for col in display_table.columns:
        if col.endswith("recall"):
            display_table[col] = display_table[col].map(lambda v: f"{v:.0%}")
 
    st.dataframe(
        display_table,
        use_container_width=True,
        hide_index=True
    )
 
    # Only call a category "strongest" if it has enough test days to mean something
    eligible = cat_table[cat_table["Test days"] >= 5]
    if eligible.empty:
        eligible = cat_table
 
    recall_col = f"{model_choice} recall"
    best_row = eligible.loc[eligible[recall_col].idxmax()]
 
    st.success(
        f"With {model_choice}, the strongest category is **{best_row['Category']}**: "
        f"{best_row[recall_col]:.0%} of its {int(best_row['Test days'])} test days "
        "were labeled correctly."
    )
 
    st.caption(
        "Categories with very few test days (usually the higher-AQI ones) are noisy, and a model trained mostly on Good and Moderate days tends to miss them."
    )
 
    st.divider()
 
    # MODEL DRIVERS
    st.header("What Drives the Prediction?")
 
    d1, d2 = st.columns(2)
 
    with d1:
        driver_plot = standardized_coefs.copy()
        driver_plot["Absolute Influence"] = (
            driver_plot["Standardized Coefficient"].abs()
        )
        driver_plot = driver_plot.sort_values(
            "Absolute Influence",
            ascending=True
        )
 
        fig7, ax7 = plt.subplots(figsize=(6, 4))
        ax7.barh(
            driver_plot["Variable"],
            driver_plot["Absolute Influence"]
        )
        ax7.set_title("Linear Regression: Relative Influence")
        ax7.set_xlabel("Absolute standardized coefficient")
        fig7.tight_layout()
 
        st.pyplot(fig7)
        plt.close(fig7)
 
    with d2:
        importance_plot = forest_importance.sort_values(
            "Importance",
            ascending=True
        )
 
        fig8, ax8 = plt.subplots(figsize=(6, 4))
        ax8.barh(
            importance_plot["Variable"],
            importance_plot["Importance"]
        )
        ax8.set_title("Random Forest: Feature Importance")
        ax8.set_xlabel("Importance (shares add up to 1)")
        fig8.tight_layout()
 
        st.pyplot(fig8)
        plt.close(fig8)
 
    raw_coefs = dict(
        zip(
            FEATURES,
            models[LINEAR_NAME].coef_
        )
    )
 
    driver_table = pd.DataFrame(
        {
            "Variable": [
                "Previous-Day AQI",
                "Traffic Volume",
                "Daily Avg Dew Point (°C)"
            ],
            "Interpretation (linear regression)": [
                (
                    f"+10 AQI yesterday is associated with about "
                    f"{raw_coefs['Previous-Day AQI'] * 10:+.1f} AQI today, "
                    "holding the other variables constant."
                ),
                (
                    f"+10,000 traffic units is associated with about "
                    f"{raw_coefs['Traffic Volume'] * 10000:+.2f} AQI, "
                    "holding the other variables constant."
                ),
                (
                    f"+1°C dew point is associated with about "
                    f"{raw_coefs['Daily Avg Dew Point (°C)']:+.2f} AQI, "
                    "holding the other variables constant."
                )
            ]
        }
    )
 
    st.dataframe(
        driver_table,
        use_container_width=True,
        hide_index=True
    )
 
    top_linear = standardized_coefs.loc[
        standardized_coefs["Standardized Coefficient"].abs().idxmax(),
        "Variable"
    ]
    top_forest = forest_importance.loc[
        forest_importance["Importance"].idxmax(),
        "Variable"
    ]
 
    if top_linear == top_forest:
        driver_text = (
            f"**Main driver:** both models rank **{top_linear}** first. "
            "The other variables have smaller effects once all variables are considered together."
        )
    else:
        driver_text = (
            f"**Main driver:** linear regression ranks **{top_linear}** first, "
            f"while the random forest ranks **{top_forest}** first."
        )
 
    st.write(driver_text)
 
    st.divider()
 
    st.header("What Does the Model Solve?")
 
    st.write(
        """
        The app turns recent AQI, traffic, and weather conditions into a single
        daily PM2.5 AQI estimate and a predicted AQI category. This gives users a
        simple way to identify days that may need closer monitoring, in a city where
        PM2.5 contributes to about 2,000 deaths a year.
 
        The models are intentionally simple for this project. A real operational
        forecast would need additional variables such as wind speed, precipitation,
        temperature, humidity, smoke events, and more consistent traffic coverage.
        """
    )
