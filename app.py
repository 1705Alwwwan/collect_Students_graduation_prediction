import streamlit as st
import pandas as pd

from modules.preprocessing import (
    load_dataset,
    validate_dataset,
    preprocess_data
)
from modules.eda import (
    summary,
    plot_histogram,
    plot_count,
    plot_pie,
    plot_box,
    plot_scatter,
    plot_heatmap,
    feature_statistics,
    correlation_rank
)
from modules.feature_selection import (
    select_kbest,
    mutual_information,
    random_forest_importance,
    top_features,
    selected_feature_names,
    plot_feature_score,
    feature_summary
)
from modules.modeling import (
    train_models,
    feature_importance,
    cross_validation,
    model_information
)
from modules.evaluation import (
    evaluate_model,
    plot_confusion,
    plot_roc_curve,
    classification_dataframe,
    confusion_dataframe,
    compare_models,
    plot_model_comparison,
    best_model
)
from modules.prediction import (
    create_input_dataframe,
    predict,
    batch_prediction,
    prediction_summary,
    input_template
)
from modules.interpretation import (
    interpret_prediction,
    interpretation_summary
)
# ===============================
# KONFIGURASI HALAMAN
# ===============================
st.set_page_config(
    page_title="Prediksi Kelulusan Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

# ===============================
# HEADER
# ===============================
st.title("🎓 Prediksi Kelulusan Mahasiswa")
st.caption("Machine Learning | Jawa Barat (2010–2020)")

st.markdown("""
Aplikasi ini digunakan untuk memprediksi kelulusan mahasiswa menggunakan:

- Decision Tree
- Random Forest
- Logistic Regression
""")

# ===============================
# SIDEBAR
# ===============================
st.sidebar.header("📚 Menu")

menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "🏠 Home",
        "📂 Dataset",
        "🧹 Data Preparation",
        "📊 EDA",
        "🎯 Feature Selection",
        "🤖 Model Training",
        "📈 Evaluation",
        "🔮 Prediction",
        "💡 Interpretation"
    ]
)

uploaded = st.sidebar.file_uploader(
    "Upload Dataset CSV",
    type=["csv"]
)

# ===============================
# CEK DATASET
# ===============================
if uploaded is None:

    if menu == "🏠 Home":
        st.info("Silakan upload dataset CSV terlebih dahulu.")

        st.markdown("""
### Tahapan Machine Learning

1. Upload Dataset
2. Data Preparation
3. Exploratory Data Analysis
4. Feature Selection
5. Model Training
6. Evaluation
7. Prediction
8. Interpretation
        """)

    else:
        st.warning("Upload dataset terlebih dahulu.")

    st.stop()

# ===============================
# LOAD DATASET
# ===============================
try:

    df = load_dataset(uploaded)

    validate_dataset(df)

except Exception as e:

    st.error(e)

    st.stop()

# ===============================
# PREPROCESSING
# ===============================
with st.spinner("Sedang melakukan preprocessing..."):

    result = preprocess_data(df)

clean = result["clean_df"]

# simpan agar nanti dipakai semua menu
st.session_state["result"] = result

# ===============================
# INFO DATASET
# ===============================
st.success("Dataset berhasil dimuat")

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Jumlah Data",
    len(df)
)

m2.metric(
    "Jumlah Kolom",
    len(df.columns)
)

m3.metric(
    "Missing Value",
    int(df.isna().sum().sum())
)

m4.metric(
    "Duplicate",
    int(df.duplicated().sum())
)

st.divider()

# ==========================================================
# HOME
# ==========================================================
if menu == "🏠 Home":

    st.header("Tentang Aplikasi")

    st.write("""
Aplikasi ini dibuat untuk memprediksi kelulusan mahasiswa
menggunakan tiga algoritma Machine Learning.

Semua proses akan dilakukan secara otomatis setelah dataset
diupload.
""")

    st.subheader("Algoritma")

    c1, c2, c3 = st.columns(3)

    c1.info("Decision Tree")

    c2.info("Random Forest")

    c3.info("Logistic Regression")

# ==========================================================
# DATASET
# ==========================================================
elif menu == "📂 Dataset":

    st.header("Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Dataset",
        csv,
        "dataset.csv",
        "text/csv"
    )

# ==========================================================
# PREPROCESSING
# ==========================================================
elif menu == "🧹 Data Preparation":

    st.header("Data Preparation")

    c1, c2 = st.columns(2)

    c1.metric(
        "Data Awal",
        len(df)
    )

    c2.metric(
        "Data Bersih",
        len(clean)
    )

    st.write("### Ringkasan")

    st.write(result["info"])

    st.write("### Dataset Setelah Preprocessing")

    st.dataframe(
        clean,
        use_container_width=True
    )

# ==========================================================
# EDA
# ==========================================================
elif menu == "📊 EDA":

    st.header("📊 Exploratory Data Analysis")

    clean = result["clean_df"]

    # ============================
    # Dataset Summary
    # ============================

    with st.expander("📄 Ringkasan Dataset", expanded=True):

        info = summary(clean)

        st.write("**Shape**")

        st.write(info["Shape"])

        st.write("**Missing Value**")

        st.dataframe(info["Missing Value"])

        st.write("**Duplicate**")

        st.write(info["Duplicate"])

        st.write("**Statistik Deskriptif**")

        st.dataframe(info["Describe"])

    st.divider()

    # ============================
    # Histogram
    # ============================

    st.subheader("Histogram")

    c1, c2 = st.columns(2)

    with c1:

        st.pyplot(
            plot_histogram(
                clean,
                "IPK_Sementara"
            )
        )

    with c2:

        st.pyplot(
            plot_histogram(
                clean,
                "Presensi"
            )
        )

    st.divider()

    # ============================
    # Count Plot
    # ============================

    st.subheader("Distribusi Data")

    c1, c2 = st.columns(2)

    with c1:

        st.pyplot(
            plot_count(
                clean,
                "Kabupaten"
            )
        )

    with c2:

        st.pyplot(
            plot_count(
                clean,
                "Tahun_Masuk"
            )
        )

    st.divider()

    # ============================
    # Pie Chart
    # ============================

    st.subheader("Pie Chart")

    c1, c2 = st.columns(2)

    with c1:

        st.pyplot(
            plot_pie(
                clean,
                "Status"
            )
        )

    with c2:

        st.pyplot(
            plot_pie(
                clean,
                "Jenis_Kelamin"
            )
        )

    st.divider()

    # ============================
    # Boxplot
    # ============================

    st.subheader("Boxplot")

    c1, c2 = st.columns(2)

    with c1:

        st.pyplot(
            plot_box(
                clean,
                "IPK_Sementara"
            )
        )

    with c2:

        st.pyplot(
            plot_box(
                clean,
                "Presensi"
            )
        )

    st.divider()

    # ============================
    # Scatter
    # ============================

    st.subheader("Scatter Plot")

    st.pyplot(
        plot_scatter(
            clean,
            "IPK_Sementara",
            "Presensi"
        )
    )

    st.divider()

    # ============================
    # Heatmap
    # ============================

    st.subheader("Correlation Heatmap")

    st.pyplot(
        plot_heatmap(
            clean
        )
    )

    st.divider()

    # ============================
    # Statistik
    # ============================

    st.subheader("Feature Statistics")

    st.dataframe(
        feature_statistics(
            clean
        ),
        use_container_width=True
    )

    st.divider()

    # ============================
    # Korelasi
    # ============================

    st.subheader("Correlation Ranking")

    st.dataframe(
        correlation_rank(
            clean,
            "Status"
        )
    )


# ==========================================================
# FEATURE SELECTION
# ==========================================================

elif menu == "🎯 Feature Selection":

    st.header("🎯 Feature Selection")

    X = result["X"]
    y = result["y"]

    tab1, tab2, tab3 = st.tabs([
        "Chi-Square",
        "Mutual Information",
        "Random Forest"
    ])

    # ==========================================
    # CHI SQUARE
    # ==========================================

    with tab1:

        st.subheader("Chi-Square Feature Selection")

        chi = select_kbest(X, y)

        st.dataframe(
            chi,
            use_container_width=True
        )

        st.pyplot(
            plot_feature_score(
                chi,
                "Score"
            )
        )

        st.success("Top 10 Feature")

        st.write(
            selected_feature_names(chi)
        )

    # ==========================================
    # MUTUAL INFORMATION
    # ==========================================

    with tab2:

        st.subheader("Mutual Information")

        mi = mutual_information(X, y)

        st.dataframe(
            mi,
            use_container_width=True
        )

        st.pyplot(
            plot_feature_score(
                mi,
                "Score"
            )
        )

        st.success("Top 10 Feature")

        st.write(
            selected_feature_names(mi)
        )

    # ==========================================
    # RANDOM FOREST
    # ==========================================

    with tab3:

        st.subheader("Random Forest Feature Importance")

        rf = random_forest_importance(X, y)

        st.dataframe(
            rf,
            use_container_width=True
        )

        st.pyplot(
            plot_feature_score(
                rf,
                "Importance"
            )
        )

        st.success("Top 10 Feature")

        st.write(
            selected_feature_names(rf)
        )

    st.divider()

    # ==========================================
    # PERBANDINGAN
    # ==========================================

    st.subheader("📊 Perbandingan Feature Selection")

    compare = feature_summary(
        chi,
        rf
    )

    st.dataframe(
        compare,
        use_container_width=True
    )


# ==========================================================
# MODEL TRAINING
# ==========================================================

elif menu == "🤖 Model Training":

    st.header("🤖 Model Training")

    X_train = result["X_train"]
    X_test = result["X_test"]
    y_train = result["y_train"]
    y_test = result["y_test"]

    X = result["X"]
    y = result["y"]

    feature_names = result["feature_names"]

    st.write("""
    Tekan tombol di bawah untuk melatih ketiga model Machine Learning.
    """)

    if st.button("🚀 Train Model", use_container_width=True):

        with st.spinner("Sedang melatih model..."):

            trained_models, summary = train_models(
                X_train,
                y_train
            )

        st.success("Training selesai!")

        # Simpan ke Session
        st.session_state["trained_models"] = trained_models

        st.subheader("📊 Training Summary")

        st.dataframe(
            summary,
            use_container_width=True
        )

        st.divider()

        st.subheader("📋 Model Information")

        st.dataframe(
            model_information(
                trained_models
            ),
            use_container_width=True
        )

        st.divider()

        st.subheader("🌲 Random Forest Feature Importance")

        rf = trained_models["Random Forest"]

        importance = feature_importance(
            rf,
            feature_names
        )

        if importance is not None:

            st.dataframe(
                importance,
                use_container_width=True
            )

        st.divider()

        st.subheader("✅ Cross Validation")

        model_choice = st.selectbox(

            "Pilih Model",

            list(trained_models.keys())

        )

        cv_result = cross_validation(

            trained_models[model_choice],

            X,

            y,

            cv=5

        )

        c1, c2 = st.columns(2)

        c1.metric(

            "Mean Accuracy",

            f"{cv_result['Mean Accuracy']:.4f}"

        )

        c2.metric(

            "Std",

            f"{cv_result['Std']:.4f}"

        )

        st.write("Fold Accuracy")

        st.write(cv_result["Scores"])

    else:

        st.info("Klik tombol **Train Model** untuk memulai proses training.")

# ==========================================================
# EVALUATION
# ==========================================================

# ==========================================================
# EVALUATION
# ==========================================================

elif menu == "📈 Evaluation":

    st.header("📈 Model Evaluation")

    if "trained_models" not in st.session_state:

        st.warning("Silakan lakukan **Model Training** terlebih dahulu.")

    else:

        trained_models = st.session_state["trained_models"]

        X_test = result["X_test"]
        y_test = result["y_test"]

        evaluation_result = []

        tabs = st.tabs(list(trained_models.keys()))

        for i, (name, model) in enumerate(trained_models.items()):

            with tabs[i]:

                st.subheader(name)

                metric = evaluate_model(
                    model,
                    X_test,
                    y_test
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Accuracy",
                    f"{metric['Accuracy']:.4f}"
                )

                c2.metric(
                    "Precision",
                    f"{metric['Precision']:.4f}"
                )

                c3.metric(
                    "Recall",
                    f"{metric['Recall']:.4f}"
                )

                c4.metric(
                    "F1 Score",
                    f"{metric['F1 Score']:.4f}"
                )

                if "ROC AUC" in metric:

                    st.metric(
                        "ROC AUC",
                        f"{metric['ROC AUC']:.4f}"
                    )

                st.markdown("### Classification Report")

                st.dataframe(

                    classification_dataframe(

                        metric["Classification Report"]

                    ),

                    use_container_width=True

                )

                st.markdown("### Confusion Matrix")

                st.pyplot(

                    plot_confusion(

                        metric["Confusion Matrix"]

                    )

                )

                roc = plot_roc_curve(

                    model,

                    X_test,

                    y_test

                )

                if roc is not None:

                    st.markdown("### ROC Curve")

                    st.pyplot(roc)

                evaluation_result.append({

                    "Model": name,

                    "Accuracy": metric["Accuracy"],

                    "Precision": metric["Precision"],

                    "Recall": metric["Recall"],

                    "F1 Score": metric["F1 Score"],

                    "ROC AUC": metric.get("ROC AUC", None)

                })

        st.divider()

        st.header("📊 Perbandingan Model")

        compare = compare_models(
            evaluation_result
        )

        st.dataframe(
            compare,
            use_container_width=True
        )

        st.pyplot(
            plot_model_comparison(compare)
        )

        best = best_model(compare)

        st.success(
            f"""
Model Terbaik : **{best['Model']}**

Accuracy : **{best['Accuracy']:.4f}**
"""
        )

        st.download_button(

            "📥 Download Evaluation",

            compare.to_csv(index=False),

            "hasil_evaluasi.csv",

            "text/csv"

        )

# ==========================================================
# MENU LAIN
# ==========================================================

# ==========================================================
# PREDICTION
# ==========================================================

elif menu == "🔮 Prediction":

    st.header("🔮 Prediksi Kelulusan Mahasiswa")

    if "trained_models" not in st.session_state:

        st.warning("Silakan lakukan **Model Training** terlebih dahulu.")

    else:

        trained_models = st.session_state["trained_models"]

        model_name = st.selectbox(
            "Pilih Model",
            list(trained_models.keys())
        )

        model = trained_models[model_name]

        st.subheader("Input Data Mahasiswa")

        c1, c2 = st.columns(2)

        with c1:

            tahun = st.number_input(
                "Tahun Masuk",
                2010,
                2030,
                2020
            )

            jk = st.selectbox(
                "Jenis Kelamin",
                [0,1],
                format_func=lambda x:
                "Laki-laki" if x==0 else "Perempuan"
            )

            usia = st.number_input(
                "Usia Masuk",
                15,
                40,
                18
            )

            kabupaten = st.number_input(
                "Kabupaten (Encoded)",
                0,
                100,
                0
            )

            ips1 = st.number_input(
                "IPS 1",
                0.0,
                4.0,
                3.0
            )

            ips2 = st.number_input(
                "IPS 2",
                0.0,
                4.0,
                3.0
            )

            ips3 = st.number_input(
                "IPS 3",
                0.0,
                4.0,
                3.0
            )

            ips4 = st.number_input(
                "IPS 4",
                0.0,
                4.0,
                3.0
            )

        with c2:

            ipk = st.number_input(
                "IPK Sementara",
                0.0,
                4.0,
                3.0
            )

            sks = st.number_input(
                "SKS Lulus",
                0,
                160,
                120
            )

            ulang = st.number_input(
                "Jumlah Mengulang",
                0,
                20,
                0
            )

            cuti = st.number_input(
                "Jumlah Cuti",
                0,
                10,
                0
            )

            penghasilan = st.selectbox(
                "Penghasilan Orang Tua",
                [0,1,2]
            )

            beasiswa = st.selectbox(
                "Beasiswa",
                [0,1]
            )

            organisasi = st.selectbox(
                "Aktif Organisasi",
                [0,1]
            )

            presensi = st.slider(
                "Presensi",
                0,
                100,
                90
            )

        if st.button("🔍 Prediksi", use_container_width=True):

            data = {

                "Tahun_Masuk": tahun,

                "Jenis_Kelamin": jk,

                "Usia_Masuk": usia,

                "Kabupaten": kabupaten,

                "IPS1": ips1,

                "IPS2": ips2,

                "IPS3": ips3,

                "IPS4": ips4,

                "IPK_Sementara": ipk,

                "SKS_Lulus": sks,

                "Jumlah_Mengulang": ulang,

                "Jumlah_Cuti": cuti,

                "Penghasilan_Ortu": penghasilan,

                "Beasiswa": beasiswa,

                "Aktif_Organisasi": organisasi,

                "Presensi": presensi

            }

            input_df = create_input_dataframe(data)

            # Scaling menggunakan scaler hasil preprocessing
            scaler = result["scaler"]

            feature_names = result["X"].columns

            input_scaled = pd.DataFrame(
                scaler.transform(input_df),
                columns=feature_names
            )

            prediction = predict(
                model,
                input_scaled
            )

            # ==============================
            # SIMPAN KE SESSION
            # ==============================

            st.session_state["prediction_result"] = prediction
            st.session_state["prediction_input"] = data
            st.session_state["prediction_model"] = model_name

            st.success("Prediksi Berhasil")

            c1, c2 = st.columns(2)

            c1.metric(
                "Hasil Prediksi",
                prediction["label"]
            )

            if prediction["probability"] is not None:

                c2.metric(
                    "Probabilitas",
                    f"{prediction['probability']:.2%}"
                )

            if "class_probability" in prediction:

                st.subheader("Probabilitas Tiap Kelas")

                st.dataframe(
                    pd.DataFrame(
                        prediction["class_probability"],
                        index=["Probability"]
                    ),
                    use_container_width=True
                )



# ==========================================================
# INTERPRETATION
# ==========================================================

elif menu == "💡 Interpretation":

    st.header("💡 Interpretasi Hasil Prediksi")

    if "prediction_result" not in st.session_state:

        st.warning("Silakan lakukan **Prediction** terlebih dahulu.")

    else:

        prediction_result = st.session_state["prediction_result"]

        input_data = st.session_state["prediction_input"]

        interpretation = interpret_prediction(

            input_data=input_data,

            prediction=prediction_result["prediction"],

            probability=prediction_result.get("probability")

        )

        # =====================================
        # KESIMPULAN
        # =====================================

        st.success(interpretation["conclusion"])

        if interpretation["confidence"] is not None:

            st.metric(

                "Confidence",

                interpretation["confidence"]

            )

        st.divider()

        # =====================================
        # KELEBIHAN
        # =====================================

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("✅ Kelebihan")

            if interpretation["strengths"]:

                for item in interpretation["strengths"]:

                    st.success(item)

            else:

                st.info("Tidak ada.")

        # =====================================
        # KEKURANGAN
        # =====================================

        with col2:

            st.subheader("⚠️ Kekurangan")

            if interpretation["weaknesses"]:

                for item in interpretation["weaknesses"]:

                    st.warning(item)

            else:

                st.info("Tidak ada.")

        st.divider()

        # =====================================
        # INFORMASI TAMBAHAN
        # =====================================

        st.subheader("📋 Informasi")

        for item in interpretation["messages"]:

            st.write("•", item)

        st.divider()

        # =====================================
        # REKOMENDASI
        # =====================================

        st.subheader("🎯 Rekomendasi")

        if interpretation["recommendations"]:

            for item in interpretation["recommendations"]:

                st.info(item)

        else:

            st.success("Tidak ada rekomendasi tambahan.")

        st.divider()

        # =====================================
        # SUMMARY
        # =====================================

        st.subheader("📊 Ringkasan")

        summary = interpretation_summary(

            interpretation

        )

        st.dataframe(

            summary,

            use_container_width=True

        )