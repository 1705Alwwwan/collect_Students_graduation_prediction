import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import (
    SelectKBest,
    chi2,
    mutual_info_classif
)
from sklearn.ensemble import RandomForestClassifier

sns.set_style("whitegrid")


# ======================================================
# CHI-SQUARE
# ======================================================

def select_kbest(X, y, k=10):

    X_nonneg = X.copy()

    X_nonneg[X_nonneg < 0] = 0

    selector = SelectKBest(
        score_func=chi2,
        k=min(k, X.shape[1])
    )

    selector.fit(X_nonneg, y)

    result = pd.DataFrame({

        "Feature": X.columns,

        "Score": selector.scores_

    })

    return result.sort_values(
        "Score",
        ascending=False
    )


# ======================================================
# MUTUAL INFORMATION
# ======================================================

def mutual_information(X, y):

    score = mutual_info_classif(
        X,
        y,
        random_state=42
    )

    result = pd.DataFrame({

        "Feature": X.columns,

        "Score": score

    })

    return result.sort_values(
        "Score",
        ascending=False
    )


# ======================================================
# RANDOM FOREST IMPORTANCE
# ======================================================

def random_forest_importance(X, y):

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    result = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

    })

    return result.sort_values(
        "Importance",
        ascending=False
    )


# ======================================================
# TOP FEATURE
# ======================================================

def top_features(df, n=10):

    return df.head(n)


# ======================================================
# FEATURE YANG TERPILIH
# ======================================================

def selected_feature_names(df, n=10):

    return df.head(n)["Feature"].tolist()


# ======================================================
# BAR CHART
# ======================================================

def plot_feature_score(df, score_column):

    fig, ax = plt.subplots(figsize=(10,5))

    sns.barplot(

        data=df,

        x=score_column,

        y="Feature",

        palette="viridis",

        ax=ax

    )

    ax.set_title("Feature Ranking")

    return fig


# ======================================================
# COMPARISON
# ======================================================

def compare_feature_selection(

        chi_df,

        rf_df

):

    compare = pd.merge(

        chi_df,

        rf_df,

        on="Feature"

    )

    return compare


# ======================================================
# SUMMARY
# ======================================================

def feature_summary(

        chi_df,

        rf_df

):

    compare = compare_feature_selection(

        chi_df,

        rf_df

    )

    compare["Rank_Chi"] = compare["Score"].rank(

        ascending=False

    )

    compare["Rank_RF"] = compare["Importance"].rank(

        ascending=False

    )

    return compare.sort_values(

        "Rank_RF"

    )