# dashboard.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="Walmart Sales Dashboard", layout="wide")
st.title("📊 Walmart Weekly Sales: анализ факторов")

@st.cache_data
def load_data():
    path = Path("output/walmart_clean.csv")
    df = pd.read_csv(path, parse_dates=['Date'])
    return df

df = load_data()

# Боковая панель: фильтры
st.sidebar.header("Фильтры")
stores = st.sidebar.multiselect("Магазины", sorted(df['Store'].unique()),
                                default=sorted(df['Store'].unique())[:5])
date_range = st.sidebar.date_input("Диапазон дат",
                                   [df['Date'].min(), df['Date'].max()])
holiday_filter = st.sidebar.radio("Праздничные недели", ["Все", "Только праздники", "Без праздников"])

mask = (df['Store'].isin(stores)) & (df['Date'].between(*date_range))
if holiday_filter == "Только праздники":
    mask &= df['Holiday_Flag'] == 1
elif holiday_filter == "Без праздников":
    mask &= df['Holiday_Flag'] == 0
filtered = df[mask]

# KPI
col1, col2, col3 = st.columns(3)
col1.metric("Средние продажи", f"${filtered['Weekly_Sales'].mean():,.0f}")
col2.metric("Максимум за неделю", f"${filtered['Weekly_Sales'].max():,.0f}")
col3.metric("Доля праздничных недель", f"{filtered['Holiday_Flag'].mean()*100:.1f}%")

# График динамики
fig_trend = px.line(filtered, x='Date', y='Weekly_Sales', color='Store',
                    title="Динамика недельных продаж по магазинам")
st.plotly_chart(fig_trend, use_container_width=True)

# Сравнение магазинов
store_avg = filtered.groupby('Store')['Weekly_Sales'].mean().reset_index()
fig_bar = px.bar(store_avg, x='Store', y='Weekly_Sales',
                 title="Средние недельные продажи по магазинам")
st.plotly_chart(fig_bar, use_container_width=True)

# Влияние праздников
fig_box = px.box(filtered, x='Holiday_Flag', y='Weekly_Sales',
                 title="Распределение продаж: праздники vs обычные недели")
st.plotly_chart(fig_box, use_container_width=True)

# Корреляция с внешними факторами (тепловая карта)
corr_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
corr = filtered[corr_cols].corr()
fig_heat = px.imshow(corr, text_auto=".3f", aspect="auto",
                     title="Корреляция с внешними факторами")
st.plotly_chart(fig_heat, use_container_width=True)

st.caption("Данные: Walmart Sales (2010–2012). Дашборд обновляется при изменении фильтров.")
