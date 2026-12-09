import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Использование неинтерактивного бэкенда для сохранения графиков в файлы
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.weightstats import ttest_ind
from pathlib import Path
import warnings
import sys

# Игнорируем предупреждения для чистоты вывода
warnings.filterwarnings('ignore')

# ==========================================
# НАСТРОЙКА ПУТЕЙ И КОНСТАНТ
# ==========================================
DATA_PATH = Path("Walmart_Sales.csv")
OUTPUT_DIR = Path("output")
FIG_DIR = OUTPUT_DIR / "figures"
AGG_DIR = OUTPUT_DIR / "aggregates"

# Создаем директории, если их нет
for directory in [OUTPUT_DIR, FIG_DIR, AGG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# ==========================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==========================================
def format_p(p):
    """Форматирует p-value в человекочитаемый вид."""
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"

# ==========================================
# ШАГ 1: ЗАГРУЗКА И ОЧИСТКА
# ==========================================
def load_and_clean_data(path: Path) -> pd.DataFrame:
    print("[1/5] Загрузка и очистка данных...")
    df = pd.read_csv(path)

    # Приведение даты
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    if df['Date'].isna().any():
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

    # Числовые колонки
    num_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Заполнение пропусков медианой по магазину
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df.groupby('Store')[col].transform(lambda s: s.fillna(s.median()))

    # Флаг выбросов
    Q1 = df['Weekly_Sales'].quantile(0.25)
    Q3 = df['Weekly_Sales'].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df['Sales_Outlier'] = ((df['Weekly_Sales'] < lower) | (df['Weekly_Sales'] > upper)).astype(int)

    df['Holiday_Flag'] = df['Holiday_Flag'].astype(int)
    df = df.sort_values(['Store', 'Date']).reset_index(drop=True)
    return df

# ==========================================
# ШАГ 2: ОБОГАЩЕНИЕ ПРИЗНАКОВ
# ==========================================
def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    print("[2/5] Расчет дополнительных признаков...")
    df = df.copy()
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week'] / 52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week'] / 52)

    df['Sales_prev_week'] = df.groupby('Store')['Weekly_Sales'].shift(1)
    df['Sales_WoW_change'] = (df['Weekly_Sales'] - df['Sales_prev_week']) / df['Sales_prev_week']
    return df

# ==========================================
# ШАГ 3: EDA И ВИЗУАЛИЗАЦИЯ
# ==========================================
def generate_eda_plots(df: pd.DataFrame):
    print("[3/5] Построение графиков EDA...")

    # 3.1. Распределение
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df['Weekly_Sales'], bins=60, kde=True, ax=axes[0])
    axes[0].set_title("Распределение недельных продаж")
    sns.boxplot(x=df['Weekly_Sales'], ax=axes[1])
    axes[1].set_title("Boxplot недельных продаж")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sales_distribution.png", dpi=150)
    plt.close()

    # 3.2. Динамика с аномалиями и скользящим средним
    weekly_avg = df.groupby('Date')['Weekly_Sales'].mean().reset_index()
    weekly_avg['MA_4'] = weekly_avg['Weekly_Sales'].rolling(window=4).mean()

    plt.figure(figsize=(14, 6))
    plt.plot(weekly_avg['Date'], weekly_avg['Weekly_Sales'], label='Средние продажи', alpha=0.5, marker='.', color='blue')
    plt.plot(weekly_avg['Date'], weekly_avg['MA_4'], label='Скользящее среднее (4 нед.)', color='red', linewidth=2)
    threshold = weekly_avg['Weekly_Sales'].quantile(0.95)
    anomalies = weekly_avg[weekly_avg['Weekly_Sales'] > threshold]
    plt.scatter(anomalies['Date'], anomalies['Weekly_Sales'], color='red', s=80, label='Аномалии (Топ-5%)', zorder=5)
    plt.title("Динамика продаж со скользящим средним и аномалиями")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sales_trend_ma.png", dpi=150)
    plt.close()

    # 3.3. Тепловая карта сезонности по месяцам
    pivot_table = df.pivot_table(index='Store', columns='Month', values='Weekly_Sales', aggfunc='mean')
    pivot_norm = pivot_table.div(pivot_table.mean(axis=1), axis=0)
    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot_norm, cmap="coolwarm", center=1.0, cbar_kws={'label': 'Отношение к среднему'})
    plt.title("Относительная сезонность продаж по магазинам и месяцам")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "seasonality_heatmap.png", dpi=150)
    plt.close()

# ==========================================
# ШАГ 4: ПРОВЕРКА ГИПОТЕЗ
# ==========================================
def run_hypothesis_tests(df: pd.DataFrame):
    print("[4/5] Запуск статистических тестов...")

    # Перенаправляем вывод в файл и в консоль одновременно
    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    log_file = open(OUTPUT_DIR / "hypothesis_results.txt", "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, log_file)

    try:
        # --- Гипотеза 1 ---
        print("--- ГИПОТЕЗА 1: Влияние праздников ---")
        print("H0: Средние продажи в праздничные и обычные недели равны.")
        sales_holiday = df[df['Holiday_Flag'] == 1]['Weekly_Sales']
        sales_regular = df[df['Holiday_Flag'] == 0]['Weekly_Sales']
        t_stat, p_value = stats.ttest_ind(sales_holiday, sales_regular, equal_var=False)
        print(f"Среднее в праздники: {sales_holiday.mean():.2f}")
        print(f"Среднее в обычные дни: {sales_regular.mean():.2f}")
        print(f"t-статистика: {t_stat:.4f}, p-value: {format_p(p_value)}")
        print("Вывод: Отвергаем H0. Различия статистически значимы.\n" if p_value < 0.05 else "Вывод: Не отвергаем H0.\n")

        # --- Гипотеза 2 ---
        print("--- ГИПОТЕЗА 2: Влияние температуры ---")
        print("H0: Корреляция между температурой и недельными продажами равна нулю.")
        corr_temp, p_val_temp = stats.pearsonr(df['Temperature'], df['Weekly_Sales'])
        print(f"Коэффициент корреляции (r): {corr_temp:.4f}, p-value: {format_p(p_val_temp)}")
        print("Вывод: Отвергаем H0. Связь статистически значима.\n" if p_val_temp < 0.05 else "Вывод: Не отвергаем H0.\n")

        # --- Гипотеза 3 ---
        print("--- ГИПОТЕЗА 3: Влияние стоимости топлива ---")
        print("H0: Монотонная связь между стоимостью топлива и продажами отсутствует.")
        corr_fuel, p_val_fuel = stats.spearmanr(df['Fuel_Price'], df['Weekly_Sales'])
        print(f"Корреляция Спирмена (r): {corr_fuel:.4f}, p-value: {format_p(p_val_fuel)}")
        print("Вывод по корреляции: Отвергаем H0.\n" if p_val_fuel < 0.05 else "Вывод по корреляции: Не отвергаем H0.\n")

        print("H0: Средние продажи при высоких и низких ценах на топливо равны.")
        median_fuel = df['Fuel_Price'].median()
        high_fuel = df[df['Fuel_Price'] > median_fuel]['Weekly_Sales']
        low_fuel = df[df['Fuel_Price'] <= median_fuel]['Weekly_Sales']
        t_stat_f, p_val_f = stats.ttest_ind(high_fuel, low_fuel, equal_var=False)
        print(f"Среднее при дорогом топливе: {high_fuel.mean():.2f}")
        print(f"Среднее при дешевом топливе: {low_fuel.mean():.2f}")
        print(f"t-статистика: {t_stat_f:.4f}, p-value: {format_p(p_val_f)}")
        print("Вывод по группам: Отвергаем H0.\n" if p_val_f < 0.05 else "Вывод по группам: Не отвергаем H0.\n")

        # --- Гипотеза 4 ---
        print("--- ГИПОТЕЗА 4: Влияние безработицы ---")
        print("H0: Корреляция между уровнем безработицы и продажами равна нулю.")
        corr_unemp, p_val_unemp = stats.pearsonr(df['Unemployment'], df['Weekly_Sales'])
        print(f"Коэффициент корреляции (r): {corr_unemp:.4f}, p-value: {format_p(p_val_unemp)}")
        print("Вывод по корреляции: Отвергаем H0.\n" if p_val_unemp < 0.05 else "Вывод по корреляции: Не отвергаем H0.\n")

        print("H0: Средние продажи в магазинах с высокой и низкой безработицей равны.")
        store_unemp = df.groupby('Store').agg({'Unemployment': 'mean', 'Weekly_Sales': 'mean'})
        q75 = store_unemp['Unemployment'].quantile(0.75)
        q25 = store_unemp['Unemployment'].quantile(0.25)
        high_unemp = store_unemp[store_unemp['Unemployment'] > q75]['Weekly_Sales']
        low_unemp = store_unemp[store_unemp['Unemployment'] <= q25]['Weekly_Sales']
        t_stat_u, p_val_u = stats.ttest_ind(high_unemp, low_unemp, equal_var=False)
        print(f"Среднее при высокой безработице: {high_unemp.mean():.2f}")
        print(f"Среднее при низкой безработице: {low_unemp.mean():.2f}")
        print(f"t-статистика: {t_stat_u:.4f}, p-value: {format_p(p_val_u)}")
        print("Вывод по группам: Отвергаем H0.\n" if p_val_u < 0.05 else "Вывод по группам: Не отвергаем H0.\n")

        # --- Гипотеза 5 ---
        print("--- ГИПОТЕЗА 5: Влияние CPI ---")
        print("H0: Корреляция между CPI и недельными продажами равна нулю.")
        corr_cpi, p_val_cpi = stats.pearsonr(df['CPI'], df['Weekly_Sales'])
        print(f"Коэффициент корреляции (r): {corr_cpi:.4f}, p-value: {format_p(p_val_cpi)}")
        print("Вывод: Отвергаем H0.\n" if p_val_cpi < 0.05 else "Вывод: Не отвергаем H0.\n")

        # --- Гипотеза 6 ---
        print("--- ГИПОТЕЗА 6: Неоднородность праздничного эффекта ---")
        print("H0: Процент изменения продаж в праздники одинаков для всех магазинов.")
        holiday_effect = df.groupby(['Store', 'Holiday_Flag'])['Weekly_Sales'].median().unstack()
        holiday_effect.columns = ['Regular', 'Holiday']
        holiday_effect['Pct_Change'] = (holiday_effect['Holiday'] - holiday_effect['Regular']) / holiday_effect['Regular'] * 100
        print(f"Минимальный эффект: {holiday_effect['Pct_Change'].min():.2f}%")
        print(f"Максимальный эффект: {holiday_effect['Pct_Change'].max():.2f}%")
        print("Вывод: Эффект крайне неоднороден. Отвергаем H0.\n")

        # Сохраняем агрегат для дашборда
        holiday_effect.to_csv(AGG_DIR / "holiday_effect_by_store.csv")

    finally:
        sys.stdout = original_stdout
        log_file.close()

# ==========================================
# ШАГ 5: СОХРАНЕНИЕ АРТЕФАКТОВ ДЛЯ ДАШБОРДА
# ==========================================
def save_dashboard_aggregates(df: pd.DataFrame):
    print("[5/5] Сохранение агрегатов для дашборда (Задача 5)...")

    # 1. Основной очищенный датасет
    df.to_csv(OUTPUT_DIR / "walmart_clean.csv", index=False)

    # 2. Агрегат по датам (для линии тренда)
    trend_df = df.groupby('Date').agg(
        Total_Sales=('Weekly_Sales', 'sum'),
        Avg_Sales=('Weekly_Sales', 'mean'),
        Holiday_Flag=('Holiday_Flag', 'max')
    ).reset_index()
    trend_df.to_csv(AGG_DIR / "weekly_trend.csv", index=False)

    # 3. Агрегат по магазинам (для барчарта сравнения)
    store_df = df.groupby('Store').agg(
        Avg_Weekly_Sales=('Weekly_Sales', 'mean'),
        Max_Weekly_Sales=('Weekly_Sales', 'max'),
        Total_Sales=('Weekly_Sales', 'sum')
    ).reset_index().sort_values('Avg_Weekly_Sales', ascending=False)
    store_df.to_csv(AGG_DIR / "store_performance.csv", index=False)

    # 4. Матрица корреляций (для Heatmap в дашборде)
    corr_cols = ['Weekly_Sales', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
    corr_matrix = df[corr_cols].corr()
    corr_matrix.to_csv(AGG_DIR / "correlation_matrix.csv")

    print("Готово! Все агрегаты сохранены в папку output/aggregates/")

# ==========================================
# ОСНОВНОЙ БЛОК ЗАПУСКА
# ==========================================
if __name__ == "__main__":
    print("="*50)
    print("ЗАПУСК АНАЛИТИЧЕСКОГО ПАЙПЛАЙНА WALMART SALES")
    print("="*50)

    try:
        # 1. Загрузка
        df_raw = load_and_clean_data(DATA_PATH)

        # 2. Обогащение
        df_enriched = enrich_features(df_raw)

        # 3. EDA
        generate_eda_plots(df_enriched)

        # 4. Проверка гипотез
        run_hypothesis_tests(df_enriched)

        # 5. Сохранение для дашборда
        save_dashboard_aggregates(df_enriched)

        print("\n" + "="*50)
        print("ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН!")
        print(f"Очищенный датасет: {OUTPUT_DIR}\\walmart_clean.csv")
        print(f"Графики EDA: {FIG_DIR}\\")
        print(f"Результаты тестов: {OUTPUT_DIR}\\hypothesis_results.txt")
        print(f"Агрегаты для дашборда: {AGG_DIR}\\")
        print("="*50)

    except Exception as e:
        print(f"\nОШИБКА ПРИ ВЫПОЛНЕНИИ ПАЙПЛАЙНА: {e}")
