import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.weightstats import ttest_ind
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Настройка стиля графиков
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

DATA_PATH = Path("Walmart_Sales.csv")
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

def load_and_clean(path: Path) -> pd.DataFrame:
    """Загружает датасет, приводит типы, проверяет пропуски и выбросы."""
    df = pd.read_csv(path)
    print("Исходная форма:", df.shape)
    print("\nТипы данных до обработки:\n", df.dtypes)

    # Приведение даты
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    if df['Date'].isna().any():
        # если формат другой – пробуем автоматический парсинг
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Проверка пропусков
    print("\nПропуски до обработки:\n", df.isna().sum())

    # Числовые колонки: приведение к float
    num_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Обработка пропусков (если есть): заполняем медианой по магазину
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df.groupby('Store')[col].transform(
                lambda s: s.fillna(s.median())
            )

    # Выбросы: отмечаем, но не удаляем (для EDA и тестов), создаём флаг
    Q1 = df['Weekly_Sales'].quantile(0.25)
    Q3 = df['Weekly_Sales'].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df['Sales_Outlier'] = ((df['Weekly_Sales'] < lower) |
                           (df['Weekly_Sales'] > upper)).astype(int)
    print(f"\nВыбросов по Weekly_Sales (IQR): {df['Sales_Outlier'].sum()} "
          f"({df['Sales_Outlier'].mean()*100:.2f}%)")

    # Убедимся, что Holiday_Flag – int
    df['Holiday_Flag'] = df['Holiday_Flag'].astype(int)

    # Сортировка по магазину и дате
    df = df.sort_values(['Store', 'Date']).reset_index(drop=True)

    print("\nТипы после обработки:\n", df.dtypes)
    print("Пропуски после обработки:\n", df.isna().sum())
    return df

df_raw = load_and_clean(DATA_PATH)

def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет временные и сезонные признаки."""
    df = df.copy()
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Quarter'] = df['Date'].dt.quarter
    df['DayOfYear'] = df['Date'].dt.dayofyear

    # Циклические признаки для недели года
    df['Week_sin'] = np.sin(2 * np.pi * df['Week'] / 52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week'] / 52)

    # Относительное изменение продаж к предыдущей неделе (внутри магазина)
    df['Sales_prev_week'] = df.groupby('Store')['Weekly_Sales'].shift(1)
    df['Sales_WoW_change'] = (df['Weekly_Sales'] - df['Sales_prev_week']) / df['Sales_prev_week']
    return df

df = enrich_features(df_raw)
df.to_csv(OUTPUT_DIR / "walmart_clean.csv", index=False)
print("Обогащённый датасет сохранён:", OUTPUT_DIR / "walmart_clean.csv")

# 2.1. Распределение Weekly_Sales
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df['Weekly_Sales'], bins=60, kde=True, ax=axes[0])
axes[0].set_title("Распределение недельных продаж")
sns.boxplot(x=df['Weekly_Sales'], ax=axes[1])
axes[1].set_title("Boxplot недельных продаж")
plt.tight_layout()
plt.savefig(FIG_DIR / "sales_distribution.png", dpi=150)
plt.show()

# 2.2. Динамика средних недельных продаж по всем магазинам
weekly_avg = df.groupby('Date')['Weekly_Sales'].mean().reset_index()
plt.figure(figsize=(14, 5))
plt.plot(weekly_avg['Date'], weekly_avg['Weekly_Sales'], marker='.', linewidth=0.8)
plt.title("Средние недельные продажи по всем магазинам (2010–2012)")
plt.xlabel("Дата"); plt.ylabel("Средние продажи, $")
plt.tight_layout()
plt.savefig(FIG_DIR / "sales_trend.png", dpi=150)
plt.show()

# 2.3. Сезонность: средние продажи по неделям года
season = df.groupby('Week')['Weekly_Sales'].mean()
plt.figure(figsize=(14, 4))
plt.plot(season.index, season.values, marker='o', markersize=3)
plt.title("Сезонный профиль: средние продажи по неделям года")
plt.xlabel("Неделя года"); plt.ylabel("Средние продажи, $")
plt.xticks(range(1, 53, 4))
plt.tight_layout()
plt.savefig(FIG_DIR / "seasonality_week.png", dpi=150)
plt.show()

# 2.4. Сравнение магазинов: топ-10 и аутсайдеры по средним продажам
store_avg = df.groupby('Store')['Weekly_Sales'].mean().sort_values()
plt.figure(figsize=(14, 5))
store_avg.plot(kind='bar')
plt.title("Средние недельные продажи по магазинам")
plt.xlabel("Номер магазина"); plt.ylabel("Средние продажи, $")
plt.tight_layout()
plt.savefig(FIG_DIR / "store_comparison.png", dpi=150)
plt.show()

def test_holiday_effect(df: pd.DataFrame):
    hol = df[df['Holiday_Flag'] == 1]['Weekly_Sales']
    non_hol = df[df['Holiday_Flag'] == 0]['Weekly_Sales']
    t_stat, p_val = stats.ttest_ind(hol, non_hol, equal_var=False)
    print(f"H0: средние продажи в праздники и обычные недели равны.")
    print(f"t-статистика = {t_stat:.3f}, p-value = {p_val:.4f}")
    print(f"Средние: праздник = ${hol.mean():,.0f}, обычная неделя = ${non_hol.mean():,.0f}")
    if p_val < 0.05:
        print("→ Различие статистически значимо (α=0.05).")
    else:
        print("→ Нет оснований отвергнуть H0.")
    return t_stat, p_val

test_holiday_effect(df)

def correlation_analysis(df: pd.DataFrame):
    cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    corr = df[cols].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".3f", cmap='coolwarm', center=0)
    plt.title("Корреляционная матрица (числовые признаки)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "corr_matrix.png", dpi=150)
    plt.show()
    print(corr['Weekly_Sales'].sort_values(ascending=False))

correlation_analysis(df)
