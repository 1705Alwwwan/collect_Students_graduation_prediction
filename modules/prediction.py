import pandas as pd
import numpy as np



# ======================================================
# MEMBUAT DATAFRAME INPUT
# ======================================================

def create_input_dataframe(data: dict):

    return pd.DataFrame([data])


# ======================================================
# VALIDASI INPUT
# ======================================================

def validate_input(data):

    if isinstance(data, pd.DataFrame):

        if data.empty:
            raise ValueError("Input kosong.")

        if data.isnull().sum().sum() > 0:
            raise ValueError("Masih ada nilai kosong.")

    elif isinstance(data, np.ndarray):

        if data.size == 0:
            raise ValueError("Input kosong.")

    else:

        raise TypeError(
            "Input harus berupa DataFrame atau ndarray."
        )

    return True


# ======================================================
# PREDIKSI
# ======================================================

def predict(model, input_df):

    validate_input(input_df)

    prediction = model.predict(input_df)[0]

    result = {

        "prediction": int(prediction),

        "label": (
            "Lulus Tepat Waktu"
            if prediction == 1
            else "Tidak Tepat Waktu"
        )

    }

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(input_df)[0]

        result["probability"] = float(np.max(probability))

        result["class_probability"] = {

            "Class 0": float(probability[0]),

            "Class 1": float(probability[1])

        }

    return result


# ======================================================
# BATCH PREDICTION
# ======================================================

def batch_prediction(model, df):

    validate_input(df)

    prediction = model.predict(df)

    result = df.copy()

    result["Prediction"] = prediction

    result["Label"] = result["Prediction"].map({

        0: "Tidak Tepat Waktu",

        1: "Lulus Tepat Waktu"

    })

    if hasattr(model, "predict_proba"):

        probability = model.predict_proba(df)

        result["Probability"] = probability.max(axis=1)

    return result


# ======================================================
# RINGKASAN PREDIKSI
# ======================================================

def prediction_summary(df):

    summary = {

        "Total Data": len(df),

        "Lulus Tepat Waktu":

            (df["Prediction"] == 1).sum(),

        "Tidak Tepat Waktu":

            (df["Prediction"] == 0).sum()

    }

    return summary


# ======================================================
# EXPORT HASIL
# ======================================================

def export_prediction(df, filename):

    df.to_csv(

        filename,

        index=False

    )


# ======================================================
# TEMPLATE INPUT
# ======================================================

def input_template():

    return {

        "Tahun_Masuk": 2020,

        "Jenis_Kelamin": 0,

        "Usia_Masuk": 18,

        "Kabupaten": 0,

        "IPS1": 3.20,

        "IPS2": 3.30,

        "IPS3": 3.40,

        "IPS4": 3.50,

        "IPK_Sementara": 3.35,

        "SKS_Lulus": 120,

        "Jumlah_Mengulang": 0,

        "Jumlah_Cuti": 0,

        "Penghasilan_Ortu": 1,

        "Beasiswa": 1,

        "Aktif_Organisasi": 1,

        "Presensi": 95

    }