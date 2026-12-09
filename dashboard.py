# dashboard.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ---------- Настройка страницы ----------
st.set_page_config(page_title="Walmart Sales Dashboard", layout="wide", page_icon="📊")
st.title("📊 Walmart Weekly Sales: анализ факторов")
st.markdown("Интерактивный дашборд по данным о недельных продажах 45 магазинов Walmart (2010–2012).")

# ---------- Загрузка данных ----------
@st.cache_data
def load_main_data():
    path = Path("output/walmart_clean.csv")
    if not path.exists():
        st.error(f"Файл {path} не найден. Пожалуйста, запустите pipeline.py.")
        st.stop()
    df = pd.read_csv(path, parse_dates=["Date"])
    return df

@st.cache_data
def load_holiday_aggregates():
    path = Path("output/aggregates/holiday_effect_by_store.csv")
    if path.exists():
        return pd.read_csv(path)
    return None

df = load_main_data()
holiday_effect_df = load_holiday_aggregates()

# ---------- Боковая панель: фильтры ----------
st.sidebar.header("Фильтры")

stores = st.sidebar.multiselect(
    "Магазины",
    sorted(df["Store"].unique()),
    default=sorted(df["Store"].unique())[:5],
)

min_date = df["Date"].min().date()
max_date = df["Date"].max().date()

date_range = st.sidebar.date_input(
    "Диапазон дат",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

holiday_filter = st.sidebar.radio(
    "Праздничные недели",
    ["Все", "Только праздники", "Без праздников"],
)

# ---------- Приведение диапазона дат к pd.Timestamp ----------
def resolve_date_range(dr, default_start, default_end):
    if isinstance(dr, (list, tuple)):
        if len(dr) == 2:
            return pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
        if len(dr) == 1:
            ts = pd.Timestamp(dr[0])
            return ts, ts
        return default_start, default_end
    if dr is None:
        return default_start, default_end
    ts = pd.Timestamp(dr)
    return ts, ts

start_dt, end_dt = resolve_date_range(date_range, df["Date"].min(), df["Date"].max())

# ---------- Формирование маски ----------
mask = (
    df["Store"].isin(stores)
    & (df["Date"] >= start_dt)
    & (df["Date"] <= end_dt)
)
if holiday_filter == "Только праздники":
    mask &= df["Holiday_Flag"] == 1
elif holiday_filter == "Без праздников":
    mask &= df["Holiday_Flag"] == 0

filtered = df[mask]

if filtered.empty:
    st.warning("По выбранным фильтрам нет данных. Расширьте диапазон или выберите магазины.")
    st.stop()

# ---------- KPI ----------
st.markdown("### Ключевые показатели (KPI)")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Средние продажи", f"${filtered['Weekly_Sales'].mean():,.0f}")
col2.metric("Максимум за неделю", f"${filtered['Weekly_Sales'].max():,.0f}")
col3.metric("Доля праздничных недель", f"{filtered['Holiday_Flag'].mean()*100:.1f}%")
col4.metric("Количество магазинов", len(filtered['Store'].unique()))

st.divider()

# ---------- Вкладки для визуализаций ----------
tab1, tab2, tab3 = st.tabs(["📈 Тренды и Магазины", "🎉 Праздничный эффект", "🌡️ Внешние факторы"])

with tab1:
    st.subheader("Динамика недельных продаж")
    fig_trend = px.line(
        filtered, x="Date", y="Weekly_Sales", color="Store",
        labels={"Weekly_Sales": "Продажи ($)", "Date": "Дата", "Store": "Магазин"},
        title="Динамика недельных продаж по магазинам"
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Сравнение эффективности магазинов")
    # такое разбиение одной строчки не вызывает ошибок в IDE:
    store_avg = filtered.groupby("Store")["Weekly_Sales"].mean().reset_index()
    store_avg = store_avg.sort_values(by="Weekly_Sales", ascending=False)
    fig_bar = px.bar(
        store_avg, x="Store", y="Weekly_Sales",
        labels={"Weekly_Sales": "Средние продажи ($)", "Store": "Номер магазина"},
        title="Средние недельные продажи по магазинам (за выбранный период)",
        color="Weekly_Sales", color_continuous_scale="Blues"
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    col_box, col_effect = st.columns(2)

    with col_box:
        st.subheader("Праздники vs Обычные недели")
        # Переименовываем флаги для красоты
        filtered['Holiday_Label'] = filtered['Holiday_Flag'].map({0: "Обычная неделя", 1: "Праздник"})
        fig_box = px.box(
            filtered, x="Holiday_Label", y="Weekly_Sales",
            color="Holiday_Label",
            labels={"Weekly_Sales": "Продажи ($)", "Holiday_Label": ""},
            title="Распределение продаж: праздники и обычные недели"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_effect:
        st.subheader("Неоднородность эффекта (Гипотеза 6)")
        if holiday_effect_df is not None:
            # Берем данные из агрегата, сформированного пайплайном
            # Но фильтруем только по тем магазинам, которые выбраны в фильтре
            valid_effect_df = holiday_effect_df[holiday_effect_df['Store'].isin(stores)]

            if not valid_effect_df.empty:
                fig_effect = px.bar(
                    valid_effect_df.sort_values('Pct_Change', ascending=False),
                    x="Store", y="Pct_Change",
                    labels={"Pct_Change": "Изменение продаж (%)", "Store": "Магазин"},
                    title="Процент изменения продаж в праздничные недели",
                    color="Pct_Change", color_continuous_scale="RdYlGn",
                )
                fig_effect.add_hline(y=0, line_dash="dash", line_color="black")
                st.plotly_chart(fig_effect, use_container_width=True)
                st.caption("Показывает, насколько сильно (в %) отличаются медианные продажи в праздники для каждого магазина.")
            else:
                st.info("Выбранные магазины отсутствуют в агрегате праздничного эффекта.")
        else:
            st.warning("Агрегат holiday_effect_by_store.csv не найден. Запустите pipeline.py.")

with tab3:
    st.subheader("Корреляция продаж с макроэкономическими и погодными факторами")

    corr_cols = ["Weekly_Sales", "Temperature", "Fuel_Price", "CPI", "Unemployment"]
    corr = filtered[corr_cols].corr()

    # Переименовываем колонки для красивого вывода
    corr = corr.rename(index={
        "Weekly_Sales": "Продажи", "Temperature": "Температура",
        "Fuel_Price": "Цена топлива", "CPI": "CPI", "Unemployment": "Безработица"
    }, columns={
        "Weekly_Sales": "Продажи", "Temperature": "Температура",
        "Fuel_Price": "Цена топлива", "CPI": "CPI", "Unemployment": "Безработица"
    })

    fig_heat = px.imshow(
        corr,
        aspect="auto",
        text_auto=True,
        title="Корреляционная матрица Пирсона",
        color_continuous_scale="RdBu_r",
        zmin=-0.2, zmax=0.2 # Ограничиваем шкалу, так как корреляции слабые
    )
    fig_heat.update_traces(texttemplate="%{z:.3f}")
    st.plotly_chart(fig_heat, use_container_width=True)
    st.info("💡 **Интерпретация:** Значения, близкие к 0, означают отсутствие линейной связи. Значимых сильных корреляций с внешними факторами не выявлено (все |r| < 0.11).")

st.caption("Данные: Walmart Sales (2010–2012). Дашборд обновляется при изменении фильтров. Источник данных: output/walmart_clean.csv и агрегаты.")
