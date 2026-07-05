
# utils.py
import os
import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = "models"
OUTPUT_DIR = "output"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_dataframe(df, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    return path

def dataframe_to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")

def save_model(model, filename):
    path = os.path.join(MODEL_DIR, filename)
    joblib.dump(model, path)
    return path

def load_model(filename):
    return joblib.load(os.path.join(MODEL_DIR, filename))

def show_dataset_info(df):
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Data", len(df))
    c2.metric("Jumlah Kolom", len(df.columns))
    c3.metric("Ukuran", f"{df.memory_usage(deep=True).sum()/1024:.2f} KB")

def show_missing_values(df):
    return pd.DataFrame({
        "Kolom": df.columns,
        "Missing": df.isnull().sum().values,
        "Persentase (%)": (df.isnull().mean()*100).round(2).values
    })

def progress(message="Memproses...", steps=100):
    bar = st.progress(0, text=message)
    for i in range(steps):
        bar.progress(i+1, text=f"{message} ({i+1}%)")
    return bar

def create_download_button(df, label="Download CSV", filename="hasil.csv"):
    st.download_button(
        label=label,
        data=dataframe_to_csv_bytes(df),
        file_name=filename,
        mime="text/csv"
    )

def model_list():
    return ["Decision Tree","Random Forest","Logistic Regression"]

def target_mapping():
    return {0:"Tidak Lulus Tepat Waktu",1:"Lulus Tepat Waktu"}

def format_probability(prob):
    return "-" if prob is None else f"{prob*100:.2f}%"

def create_input_dataframe(data):
    return pd.DataFrame([data])

def export_metrics(results, filename="hasil_evaluasi.csv"):
    df = pd.DataFrame(results)
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    return path
