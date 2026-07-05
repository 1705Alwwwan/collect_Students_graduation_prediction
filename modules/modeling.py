import os
import time
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ======================================================
# TRAIN MODEL
# ======================================================

def train_models(X_train, y_train):

    models = {

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        )

    }

    trained = {}

    summary = []

    for name, model in models.items():

        start = time.time()

        model.fit(
            X_train,
            y_train
        )

        end = time.time()

        trained[name] = model

        filename = name.lower().replace(" ", "_") + ".pkl"

        joblib.dump(
            model,
            os.path.join(
                MODEL_DIR,
                filename
            )
        )

        summary.append({

            "Model": name,

            "Training Time (s)": round(end-start,4)

        })

    return trained, pd.DataFrame(summary)


# ======================================================
# LOAD MODEL
# ======================================================

def load_model(model_name):

    filename = model_name.lower().replace(
        " ",
        "_"
    ) + ".pkl"

    return joblib.load(

        os.path.join(

            MODEL_DIR,

            filename

        )

    )


# ======================================================
# LOAD ALL MODEL
# ======================================================

def load_all_models():

    models = {}

    for file in os.listdir(MODEL_DIR):

        if file.endswith(".pkl"):

            name = file.replace(

                ".pkl",

                ""

            ).replace(

                "_",

                " "

            ).title()

            models[name] = joblib.load(

                os.path.join(

                    MODEL_DIR,

                    file

                )

            )

    return models


# ======================================================
# CROSS VALIDATION
# ======================================================

def cross_validation(

        model,

        X,

        y,

        cv=5

):

    score = cross_val_score(

        model,

        X,

        y,

        cv=cv,

        scoring="accuracy"

    )

    return {

        "Mean Accuracy": score.mean(),

        "Std": score.std(),

        "Scores": score

    }


# ======================================================
# FEATURE IMPORTANCE
# ======================================================

def feature_importance(

        model,

        feature_names

):

    if not hasattr(

            model,

            "feature_importances_"

    ):

        return None

    return pd.DataFrame({

        "Feature": feature_names,

        "Importance": model.feature_importances_

    }).sort_values(

        "Importance",

        ascending=False

    )


# ======================================================
# PREDICT
# ======================================================

def predict(

        model,

        X

):

    return model.predict(X)


# ======================================================
# PREDICT PROBABILITY
# ======================================================

def predict_probability(

        model,

        X

):

    if hasattr(

            model,

            "predict_proba"

    ):

        return model.predict_proba(X)

    return None


# ======================================================
# MODEL INFORMATION
# ======================================================

def model_information(

        trained_models

):

    info = []

    for name, model in trained_models.items():

        info.append({

            "Model": name,

            "Type": type(model).__name__

        })

    return pd.DataFrame(info)