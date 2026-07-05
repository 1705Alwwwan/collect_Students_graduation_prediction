import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

sns.set_style("whitegrid")


# ======================================================
# EVALUASI MODEL
# ======================================================

def evaluate_model(model, X_test, y_test):

    prediction = model.predict(X_test)

    result = {

        "Accuracy": accuracy_score(y_test, prediction),

        "Precision": precision_score(
            y_test,
            prediction,
            average="weighted"
        ),

        "Recall": recall_score(
            y_test,
            prediction,
            average="weighted"
        ),

        "F1 Score": f1_score(
            y_test,
            prediction,
            average="weighted"
        ),

        "Classification Report":
            classification_report(
                y_test,
                prediction,
                output_dict=True
            ),

        "Confusion Matrix":
            confusion_matrix(
                y_test,
                prediction
            )

    }

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(X_test)

        result["ROC AUC"] = roc_auc_score(
            y_test,
            probability[:,1]
        )

    return result


# ======================================================
# CONFUSION MATRIX
# ======================================================

def plot_confusion(cm):

    fig, ax = plt.subplots(figsize=(6,5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm
    ).plot(
        ax=ax,
        colorbar=False,
        cmap="Blues"
    )

    return fig


# ======================================================
# ROC CURVE
# ======================================================

def plot_roc_curve(model, X_test, y_test):

    if not hasattr(model, "predict_proba"):

        return None

    prob = model.predict_proba(X_test)

    fpr, tpr, _ = roc_curve(

        y_test,

        prob[:,1]

    )

    fig, ax = plt.subplots(figsize=(6,5))

    ax.plot(
        fpr,
        tpr,
        label="ROC Curve"
    )

    ax.plot(
        [0,1],
        [0,1],
        linestyle="--"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title("ROC Curve")

    ax.legend()

    return fig


# ======================================================
# REPORT DATAFRAME
# ======================================================

def classification_dataframe(report):

    return pd.DataFrame(report).transpose()


# ======================================================
# CONFUSION MATRIX DATAFRAME
# ======================================================

def confusion_dataframe(cm):

    return pd.DataFrame(
        cm,
        index=["Actual 0","Actual 1"],
        columns=["Pred 0","Pred 1"]
    )


# ======================================================
# PERBANDINGAN MODEL
# ======================================================

def compare_models(results):

    return pd.DataFrame(results)


# ======================================================
# BAR CHART
# ======================================================

def plot_model_comparison(df):

    fig, ax = plt.subplots(figsize=(8,5))

    sns.barplot(

        data=df,

        x="Model",

        y="Accuracy",

        palette="viridis",

        ax=ax

    )

    ax.set_ylim(0,1)

    ax.set_title("Accuracy Comparison")

    return fig


# ======================================================
# MODEL TERBAIK
# ======================================================

def best_model(df):

    return df.loc[

        df["Accuracy"].idxmax()

    ]


# ======================================================
# EXPORT CSV
# ======================================================

def export_evaluation(df, filename):

    df.to_csv(

        filename,

        index=False

    )