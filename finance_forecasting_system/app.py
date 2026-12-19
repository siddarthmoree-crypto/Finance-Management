"""
Finance Management & Financial Forecasting System
Single-file Streamlit app — Python 3.11.9
"""

import os
import numpy as np
import pandas as pd
import requests
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

load_dotenv()

# ---------------------------------------------------------------------------
# 1. DATA LAYER
# ---------------------------------------------------------------------------
CATEGORIES = [
    "Housing", "Groceries", "Transport", "Utilities",
    "Entertainment", "Healthcare", "Savings/Investments", "Other",
]


def generate_demo_transactions(months: int = 36, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=months, freq="MS")
    records = []

    for i, dt in enumerate(dates):
        trend = 1 + 0.008 * i
        season = 1 + 0.12 * np.sin(2 * np.pi * (dt.month - 1) / 12)

        income = round(float(5200 * trend * (1 + rng.normal(0, 0.03))), 2)
        records.append({
            "date": dt + pd.Timedelta(days=1),
            "type": "Income",
            "category": "Salary",
            "amount": income,
            "description": "Monthly salary",
        })

        base_expenses = {
            "Housing": 1400, "Groceries": 520, "Transport": 240,
            "Utilities": 180, "Entertainment": 160, "Healthcare": 110,
            "Savings/Investments": 700, "Other": 130,
        }
        for cat, base in base_expenses.items():
            amt = base * trend * season * (1 + rng.normal(0, 0.08))
            amt = max(20.0, round(float(amt), 2))
            records.append({
                "date": dt + pd.Timedelta(days=int(rng.integers(2, 25))),
                "type": "Expense",
                "category": cat,
                "amount": amt,
                "description": f"{cat} payment",
            })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_transactions() -> tuple[pd.DataFrame, str]:
    api_url = os.getenv("FINANCE_API_URL", "").strip()
    if api_url:
        try:
            resp = requests.get(api_url, timeout=5)
            resp.raise_for_status()
            df = pd.DataFrame(resp.json())
            required = {"date", "type", "category", "amount"}
            if required.issubset(df.columns):
                df["date"] = pd.to_datetime(df["date"])
                df["amount"] = pd.to_numeric(df["amount"])
                return df, f"Loaded from API: {api_url}"
        except Exception as exc:
            return generate_demo_transactions(), f"API failed ({exc}); using demo data."
    return generate_demo_transactions(), "Using built-in demo financial data."


# ---------------------------------------------------------------------------
# 2. FORECASTING LAYER
# ---------------------------------------------------------------------------
def build_monthly_series(df: pd.DataFrame, metric: str = "Net Cash Flow") -> pd.Series:
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    income = df[df["type"] == "Income"].groupby("month")["amount"].sum()
    expense = df[df["type"] == "Expense"].groupby("month")["amount"].sum()

    monthly = pd.DataFrame({"income": income, "expense": expense}).fillna(0.0)
    if metric == "Income":
        series = monthly["income"]
    elif metric == "Expense":
        series = monthly["expense"]
    else:
        series = monthly["income"] - monthly["expense"]
    return series.sort_index().asfreq("MS").fillna(0.0)


def _make_features(series: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": series.values}, index=series.index)
    df["lag_1"] = df["y"].shift(1)
    df["lag_2"] = df["y"].shift(2)
    df["lag_3"] = df["y"].shift(3)
    df["roll_3"] = df["y"].shift(1).rolling(3).mean()
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)
    return df.dropna()


def forecast_xgboost(series: pd.Series, horizon: int = 6):
    feat = _make_features(series)
    X, y = feat.drop(columns=["y"]), feat["y"]
    split = max(1, int(len(feat) * 0.8))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    model = XGBRegressor(
        n_estimators=200, max_depth=3, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=42,
    )
    model.fit(X_tr, y_tr)

    if len(X_te):
        preds = model.predict(X_te)
        mae = mean_absolute_error(y_te, preds)
        rmse = root_mean_squared_error(y_te, preds)
    else:
        mae = rmse = np.nan

    model.fit(X, y)
    history = list(series.values)
    future_dates = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    fc = []
    for dt in future_dates:
        row = pd.DataFrame([{
            "lag_1": history[-1], "lag_2": history[-2], "lag_3": history[-3],
            "roll_3": np.mean(history[-3:]),
            "month_sin": np.sin(2 * np.pi * dt.month / 12),
            "month_cos": np.cos(2 * np.pi * dt.month / 12),
        }])
        p = float(model.predict(row)[0])
        fc.append(p)
        history.append(p)
    return pd.Series(fc, index=future_dates), {"MAE": mae, "RMSE": rmse}, model


def forecast_statsmodels(series: pd.Series, horizon: int = 6):
    split = max(12, int(len(series) * 0.8))
    train, test = series.iloc[:split], series.iloc[split:]
    seasonal = 12 if len(train) >= 24 else None

    model = ExponentialSmoothing(
        train, trend="add", seasonal="add" if seasonal else None,
        seasonal_periods=seasonal, initialization_method="estimated",
    ).fit()

    if len(test):
        preds = model.forecast(len(test))
        mae = mean_absolute_error(test, preds)
        rmse = root_mean_squared_error(test, preds)
    else:
        mae = rmse = np.nan

    full = ExponentialSmoothing(
        series, trend="add", seasonal="add" if len(series) >= 24 else None,
        seasonal_periods=12 if len(series) >= 24 else None,
        initialization_method="estimated",
    ).fit()
    return full.forecast(horizon), {"MAE": mae, "RMSE": rmse}, full


def forecast_random_forest(series: pd.Series, horizon: int = 6):
    feat = _make_features(series)
    X, y = feat.drop(columns=["y"]), feat["y"]
    split = max(1, int(len(feat) * 0.8))
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_tr, y_tr)

    if len(X_te):
        preds = model.predict(X_te)
        mae = mean_absolute_error(y_te, preds)
        rmse = root_mean_squared_error(y_te, preds)
    else:
        mae = rmse = np.nan

    model.fit(X, y)
    history = list(series.values)
    future_dates = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS"
    )
    fc = []
    for dt in future_dates:
        row = pd.DataFrame([{
            "lag_1": history[-1], "lag_2": history[-2], "lag_3": history[-3],
            "roll_3": np.mean(history[-3:]),
            "month_sin": np.sin(2 * np.pi * dt.month / 12),
            "month_cos": np.cos(2 * np.pi * dt.month / 12),
        }])
        p = float(model.predict(row)[0])
        fc.append(p)
        history.append(p)
    return pd.Series(fc, index=future_dates), {"MAE": mae, "RMSE": rmse}, model


# ---------------------------------------------------------------------------
# 3. STREAMLIT UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Finance Management & Forecasting", layout="wide")
st.title("Finance Management & Financial Forecasting System")

if "transactions" not in st.session_state:
    df, source_msg = load_transactions()
    st.session_state["transactions"] = df
    st.session_state["source_msg"] = source_msg

df = st.session_state["transactions"]
st.caption(st.session_state["source_msg"])

# Sidebar filters
st.sidebar.header("Filters")
min_d, max_d = df["date"].min().date(), df["date"].max().date()
date_range = st.sidebar.date_input("Date range", [min_d, max_d])
cats = sorted(df["category"].unique().tolist())
sel_cats = st.sidebar.multiselect("Categories", cats, default=cats)

filtered = df.copy()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]
if sel_cats:
    filtered = filtered[filtered["category"].isin(sel_cats)]

# KPIs
income = filtered.loc[filtered["type"] == "Income", "amount"].sum()
expense = filtered.loc[filtered["type"] == "Expense", "amount"].sum()
net = income - expense
rate = (net / income * 100) if income else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Income", f"${income:,.2f}")
c2.metric("Total Expenses", f"${expense:,.2f}")
c3.metric("Net Savings", f"${net:,.2f}")
c4.metric("Savings Rate", f"{rate:.1f}%")

tab1, tab2, tab3 = st.tabs(["Dashboard", "Forecasting", "Transactions"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Expenses by Category")
        exp_df = filtered[filtered["type"] == "Expense"].groupby("category")["amount"].sum().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=exp_df.sort_values("amount", ascending=False),
                    x="amount", y="category", ax=ax, palette="viridis")
        ax.set_xlabel("Amount ($)"); ax.set_ylabel("")
        st.pyplot(fig); plt.close(fig)

    with col2:
        st.subheader("Monthly Cash Flow")
        monthly = build_monthly_series(filtered, "Net Cash Flow")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(monthly.index, monthly.values, marker="o", linewidth=2)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel("Net Cash Flow ($)"); ax.set_xlabel("Month")
        fig.autofmt_xdate()
        st.pyplot(fig); plt.close(fig)

with tab2:
    st.subheader("Financial Forecasting")
    a, b, c = st.columns(3)
    metric = a.selectbox("Metric", ["Net Cash Flow", "Expense", "Income"])
    model_choice = b.selectbox("Model", ["XGBoost", "Statsmodels Holt-Winters", "Random Forest"])
    horizon = c.slider("Horizon (months)", 3, 12, 6)

    series = build_monthly_series(filtered, metric)
    if len(series) < 12:
        st.warning("Select a wider date range (≥ 12 months) for reliable forecasting.")
    else:
        if model_choice == "XGBoost":
            fc, metrics, model = forecast_xgboost(series, horizon)
        elif model_choice == "Statsmodels Holt-Winters":
            fc, metrics, model = forecast_statsmodels(series, horizon)
        else:
            fc, metrics, model = forecast_random_forest(series, horizon)

        m1, m2 = st.columns(2)
        m1.metric("Holdout MAE", f"{metrics['MAE']:,.2f}" if pd.notna(metrics["MAE"]) else "N/A")
        m2.metric("Holdout RMSE", f"{metrics['RMSE']:,.2f}" if pd.notna(metrics["RMSE"]) else "N/A")

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(series.index, series.values, label="Historical", marker="o")
        ax.plot(fc.index, fc.values, label="Forecast", marker="s", linestyle="--")
        ax.set_title(f"{metric} Forecast ({model_choice})")
        ax.set_ylabel("Amount ($)"); ax.legend()
        fig.autofmt_xdate()
        st.pyplot(fig); plt.close(fig)

        st.dataframe(fc.rename("Forecast").to_frame().style.format("${:,.2f}"))

        if st.button("Save trained model (joblib)"):
            joblib.dump(model, "forecast_model.joblib")
            st.success("Model saved to forecast_model.joblib")

with tab3:
    st.subheader("Add Transaction")
    with st.form("add_tx"):
        c1, c2, c3, c4 = st.columns(4)
        tx_date = c1.date_input("Date", pd.Timestamp.today().date())
        tx_type = c2.selectbox("Type", ["Expense", "Income"])
        tx_cat = c3.text_input("Category", "Other")
        tx_amt = c4.number_input("Amount", min_value=0.01, value=50.0)
        desc = st.text_input("Description", "Manual entry")
        if st.form_submit_button("Add"):
            new_row = pd.DataFrame([{
                "date": pd.to_datetime(tx_date), "type": tx_type,
                "category": tx_cat, "amount": float(tx_amt), "description": desc,
            }])
            st.session_state["transactions"] = pd.concat([df, new_row], ignore_index=True)
            st.rerun()

    st.subheader("Transaction Records")
    st.dataframe(filtered.sort_values("date", ascending=False), use_container_width=True)
    st.download_button(
        "Download filtered CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        "transactions.csv", "text/csv",
    )