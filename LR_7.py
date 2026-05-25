import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

np.random.seed(42)
n_samples = 600
data = {
    "ID": range(1, n_samples + 1),
    "Дата": pd.date_range(start="2025-01-01", periods=n_samples, freq="D"),
    "Категория": np.random.choice(
        ["Смартфоны", "Ноутбуки", "Аксессуары", "Бытовая техника"], size=n_samples
    ),
    "Цена_USD": np.random.uniform(50, 1500, size=n_samples),
    "Количество": np.random.randint(1, 10, size=n_samples),
    "Оценка_Клиента": np.random.choice(
        [1, 2, 3, 4, 5, np.nan], size=n_samples, p=[0.05, 0.05, 0.1, 0.3, 0.4, 0.1]
    ),
    "Возврат": np.random.choice(["Да", "Нет"], size=n_samples, p=[0.15, 0.85]),
}
df = pd.DataFrame(data)
# Имитируем некорректный тип и исправляем его
df["Цена_USD"] = df["Цена_USD"].astype(str)
df["Цена_USD"] = df["Цена_USD"].astype(float).round(2)
# Добавляем расчетный признак и обрабатываем пропуски медианой
df["Выручка"] = df["Цена_USD"] * df["Количество"]
median_rating = df["Оценка_Клиента"].median()
df["Оценка_Клиента"] = df["Оценка_Клиента"].fillna(median_rating)

print(f"Базовая предобработка завершена. Размер датасета: {df.shape}")

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 1. Распределение (Histplot + KDE)
sns.histplot(df["Цена_USD"], kde=True, color="purple", bins=30, ax=axes[0, 0])
axes[0, 0].set_title("Seaborn: Распределение цен товаров")
axes[0, 0].set_xlabel("Цена (USD)")
axes[0, 0].set_ylabel("Частота")

# 2. Scatterplot
sns.scatterplot(
    data=df,
    x="Цена_USD",
    y="Выручка",
    hue="Возврат",
    alpha=0.7,
    palette="Set1",
    ax=axes[0, 1],
)
axes[0, 1].set_title("Seaborn: Зависимость выручки от цены товара")
axes[0, 1].set_xlabel("Цена товара (USD)")
axes[0, 1].set_ylabel("Общая выручка")

# 3. Violinplot (с фиксом cut=0, чтобы оценки не улетали за границы 1-5)
sns.violinplot(
    data=df,
    x="Категория",
    y="Оценка_Клиента",
    palette="pastel",
    hue="Категория",
    legend=False,
    cut=0,
    ax=axes[1, 0],
)
axes[1, 0].set_title("Seaborn: Плотность оценок по категориям")
axes[1, 0].set_xlabel("Категория товара")
axes[1, 0].set_ylabel("Оценка")

# 4. Heatmap корреляций
numeric_df = df[["Цена_USD", "Количество", "Оценка_Клиента", "Выручка"]]
corr = numeric_df.corr()
sns.heatmap(
    corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=axes[1, 1]
)
axes[1, 1].set_title("Seaborn: Матрица корреляции признаков")

plt.tight_layout()
plt.savefig("seaborn_plots_all.png", dpi=300)

df_trend = df.groupby("Дата")["Выручка"].sum().reset_index()
df_cat = df.groupby("Категория")["Выручка"].sum().reset_index()

# 1. Scatterplot
fig1 = px.scatter(
    df,
    x="Цена_USD",
    y="Выручка",
    color="Категория",
    size="Количество",
    title="Plotly: Интерактивный Scatterplot (Цена vs Выручка)",
)
fig1.write_html("plotly_1_scatterplot.html")

# 2. Line plot
fig2 = px.line(df_trend, x="Дата", y="Выручка", title="Plotly: Тренд выручки по дням")
fig2.write_html("plotly_2_lineplot.html")

# 3. Bar chart
fig3 = px.bar(
    df_cat,
    x="Категория",
    y="Выручка",
    color="Категория",
    title="Plotly: Продажи по категориям",
)
fig3.write_html("plotly_3_barchart.html")

# 4. Heatmap корреляций
fig4 = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    color_continuous_scale="RdBu_r",
    title="Plotly: Тепловая карта корреляции",
)
fig4.write_html("plotly_4_heatmap.html")

# 5. График с интерактивным элементом (Dropdown)
fig_menu = go.Figure()
fig_menu.add_trace(
    go.Scatter(
        x=df["Цена_USD"],
        y=df["Выручка"],
        mode="markers",
        marker=dict(color="blue"),
        name="Выручка",
    )
)
fig_menu.add_trace(
    go.Scatter(
        x=df["Цена_USD"],
        y=df["Количество"],
        mode="markers",
        marker=dict(color="orange"),
        name="Количество",
        visible=False,
    )
)
fig_menu.update_layout(
    updatemenus=[
        dict(
            active=0,
            buttons=list(
                [
                    dict(
                        label="Показать Выручку",
                        method="update",
                        args=[
                            {"visible": [True, False]},
                            {"title": "Зависимость Выручки от Цены"},
                        ],
                    ),
                    dict(
                        label="Показать Количество",
                        method="update",
                        args=[
                            {"visible": [False, True]},
                            {"title": "Зависимость Количества от Цены"},
                        ],
                    ),
                ]
            ),
            direction="down",
            showactive=True,
            x=0.1,
            xanchor="left",
            y=1.15,
            yanchor="top",
        )
    ],
    title="Plotly: Интерактивный график с выбором метрики (Dropdown)",
    xaxis_title="Цена USD",
)
fig_menu.write_html("plotly_5_dropdown.html")
plt.show()