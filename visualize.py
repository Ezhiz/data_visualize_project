"""
Скрипт для визуализации открытого датасета.
Автор: студент :)
Датасет: 'tips' (чаевые в ресторане) - встроенный в seaborn,
это открытые данные, аналог датасетов с Kaggle.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

#настройки
sns.set_theme(style="whitegrid", palette="deep")# Задаём общий стиль графиков (сетка, шрифты) — так они выглядят аккуратнее

OUTPUT_DIR = "plots"# Куда сохранять картинки
os.makedirs(OUTPUT_DIR, exist_ok=True)


#загрузка данных
def load_data() -> pd.DataFrame:
    """
    Загружаем датасет 'tips'.
    seaborn хранит его локально, поэтому интернет не нужен.
    Если хочется Kaggle-датасет — можно заменить на pd.read_csv('file.csv').
    """
    df = sns.load_dataset("tips")
    print(f"✅ Данные загружены. Размер: {df.shape}")
    print(f"Колонки: {list(df.columns)}")
    return df


#первичный аннализ
def explore_data(df: pd.DataFrame) -> None:
    """
    Быстрый просмотр данных: типы, пропуски, статистика.
    Это первый шаг любого анализа — понять, с чем работаем.
    """
    print("\n--- Первые 5 строк ---")
    print(df.head())

    print("\n--- Типы данных ---")
    print(df.dtypes)

    print("\n--- Пропуски ---")
    print(df.isnull().sum())

    print("\n--- Описательная статистика ---")
    print(df.describe())


# гистограмма
def plot_histogram(df: pd.DataFrame) -> None:
    """
    Гистограмма распределения размера счёта (total_bill).
    Показывает, какие счета встречаются чаще всего.
    """
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="total_bill", bins=20, kde=True, color="steelblue")
    plt.title("Распределение размера счёта")
    plt.xlabel("Сумма счёта ($)")
    plt.ylabel("Количество чеков")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/01_histogram.png", dpi=150)
    plt.show()


# boxplot
def plot_boxplot(df: pd.DataFrame) -> None:
    """
    Боксплот (ящик с усами) — показывает медиану, квартили и выбросы.
    Сравниваем размер счёта для курящих и некурящих.
    """
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="smoker", y="total_bill", palette="Set2")
    plt.title("Размер счёта: курящие vs некурящие")
    plt.xlabel("Курит?")
    plt.ylabel("Сумма счёта ($)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/02_boxplot.png", dpi=150)
    plt.show()


# точечный график
def plot_scatter(df: pd.DataFrame) -> None:
    """
    Точечный график: зависимость чаевых от суммы счёта.
    Цвет точек = пол официанта, размер = число гостей.
    Так можно увидеть сразу 3-4 переменные.
    """
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="total_bill",
        y="tip",
        hue="sex",
        size="size",
        alpha=0.7,
        palette="coolwarm",
    )
    plt.title("Зависимость чаевых от суммы счёта")
    plt.xlabel("Сумма счёта ($)")
    plt.ylabel("Чаевые ($)")
    plt.legend(title="Пол / Кол-во гостей", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/03_scatter.png", dpi=150)
    plt.show()


#тепловая карта
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Тепловая карта корреляций: насколько числовые признаки связаны.
    Значение близко к 1 = сильная прямая связь, к -1 = обратная.
    """
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8})
    plt.title("Матрица корреляций числовых признаков")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/04_heatmap.png", dpi=150)
    plt.show()


#столбчатая диаграмма
def plot_barplot(df: pd.DataFrame) -> None:
    """
    Столбчатая диаграмма средних значений с доверительным интервалом.
    Смотрим: в какой день недели средний счёт больше?
    """
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="day", y="total_bill", palette="viridis", errorbar="ci")
    plt.title("Средний размер счёта по дням недели")
    plt.xlabel("День недели")
    plt.ylabel("Средний счёт ($)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/05_barplot.png", dpi=150)
    plt.show()


def main() -> None:
    """Точка входа: загрузка → анализ → визуализация."""
    print("=" * 50)
    print("📊 ВИЗУАЛИЗАЦИЯ ДАТАСЕТА 'TIPS'")
    print("=" * 50)

    df = load_data()
    explore_data(df)

    # Строим все графики по очереди
    print("\n🎨 Строим графики...")
    plot_histogram(df)
    plot_boxplot(df)
    plot_scatter(df)
    plot_correlation_heatmap(df)
    plot_barplot(df)

    print(f"\n✅ Готово! Все графики сохранены в папку '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()