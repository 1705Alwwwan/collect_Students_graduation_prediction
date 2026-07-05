import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")


# =====================================================
# RINGKASAN DATASET
# =====================================================

def summary(df):

    return {
        "Shape": df.shape,
        "Columns": list(df.columns),
        "Missing Value": df.isnull().sum(),
        "Duplicate": df.duplicated().sum(),
        "Data Type": df.dtypes,
        "Describe": df.describe(include="all")
    }


# =====================================================
# HISTOGRAM
# =====================================================

def plot_histogram(df, column):

    fig, ax = plt.subplots(figsize=(7,4))

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        color="skyblue",
        edgecolor="black",
        ax=ax
    )

    ax.set_title(f"Histogram {column}")

    return fig


# =====================================================
# COUNTPLOT
# =====================================================

def plot_count(df, column):

    fig, ax = plt.subplots(figsize=(7,4))

    sns.countplot(
        data=df,
        x=column,
        palette="viridis",
        ax=ax
    )

    plt.xticks(rotation=45)

    return fig


# =====================================================
# PIE CHART
# =====================================================

def plot_pie(df, column):

    fig, ax = plt.subplots(figsize=(6,6))

    df[column].value_counts().plot.pie(
        autopct="%1.1f%%",
        startangle=90,
        ax=ax
    )

    ax.set_ylabel("")

    ax.set_title(column)

    return fig


# =====================================================
# BOXPLOT
# =====================================================

def plot_box(df, column):

    fig, ax = plt.subplots(figsize=(7,4))

    sns.boxplot(
        y=df[column],
        color="orange",
        ax=ax
    )

    ax.set_title(f"Boxplot {column}")

    return fig


# =====================================================
# SCATTER
# =====================================================

def plot_scatter(df, x, y):

    fig, ax = plt.subplots(figsize=(7,5))

    sns.scatterplot(
        data=df,
        x=x,
        y=y,
        ax=ax
    )

    return fig


# =====================================================
# HEATMAP
# =====================================================

def plot_heatmap(df):

    numeric = df.select_dtypes(include="number")

    fig, ax = plt.subplots(figsize=(10,6))

    sns.heatmap(
        numeric.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidth=.5,
        ax=ax
    )

    return fig


# =====================================================
# DISTRIBUSI NUMERIK
# =====================================================

def plot_all_numeric(df):

    numeric = df.select_dtypes(include="number")

    figs = []

    for col in numeric.columns:

        fig = plot_histogram(df, col)

        figs.append((col, fig))

    return figs


# =====================================================
# DETEKSI OUTLIER
# =====================================================

def detect_outlier(df, column):

    q1 = df[column].quantile(.25)

    q3 = df[column].quantile(.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr

    upper = q3 + 1.5 * iqr

    outlier = df[
        (df[column] < lower) |
        (df[column] > upper)
    ]

    return outlier


# =====================================================
# RANKING KORELASI
# =====================================================

def correlation_rank(df, target):

    corr = df.corr(numeric_only=True)

    ranking = corr[target].sort_values(
        ascending=False
    )

    return ranking


# =====================================================
# STATISTIK DESKRIPTIF
# =====================================================

def feature_statistics(df):

    numeric = df.select_dtypes(include="number")

    stat = pd.DataFrame({

        "Mean": numeric.mean(),

        "Median": numeric.median(),

        "Std": numeric.std(),

        "Min": numeric.min(),

        "Max": numeric.max()

    })

    return stat