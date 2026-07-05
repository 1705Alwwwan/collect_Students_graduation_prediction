# 🎓 Prediksi Kelulusan Mahasiswa Jawa Barat (2010–2020)

Aplikasi Machine Learning berbasis **Streamlit** untuk memprediksi kelulusan mahasiswa menggunakan dataset mahasiswa Jawa Barat tahun 2010–2020.

---

## 📌 Deskripsi

Project ini menerapkan tahapan Machine Learning secara lengkap mulai dari preprocessing data hingga interpretasi hasil prediksi.

Dataset berupa data akademik mahasiswa kemudian diproses menggunakan tiga algoritma Machine Learning untuk memprediksi apakah mahasiswa dapat lulus tepat waktu.

---

## 🚀 Algoritma yang Digunakan

- 🌳 Decision Tree
- 🌲 Random Forest
- 📈 Logistic Regression

---

# 📊 Tahapan Machine Learning

Project ini mengimplementasikan tahapan berikut:

### 1. Data Preparation

- Upload Dataset CSV
- Validasi Dataset
- Missing Value Handling
- Duplicate Removal
- Label Encoding
- Feature Scaling
- Train Test Split

---

### 2. Exploratory Data Analysis (EDA)

- Dataset Summary
- Missing Value Analysis
- Histogram
- Count Plot
- Pie Chart
- Boxplot
- Scatter Plot
- Heatmap Correlation
- Feature Statistics

---

### 3. Feature Selection

Menggunakan beberapa metode:

- Chi Square
- Mutual Information
- Random Forest Feature Importance

Output:

- Ranking Feature
- Grafik Feature Importance
- Top Feature

---

### 4. Model Training

Model yang dilatih:

- Decision Tree
- Random Forest
- Logistic Regression

Fitur:

- Model Saving (.pkl)
- Cross Validation
- Feature Importance
- Training Summary

---

### 5. Evaluation

Evaluasi model menggunakan:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC AUC
- Classification Report
- Confusion Matrix
- ROC Curve

---

### 6. Prediction

Prediksi dilakukan melalui form input pada Streamlit.

Output:

- Hasil Prediksi
- Probabilitas
- Confidence
- Batch Prediction (CSV)

---

### 7. Interpretation

Memberikan interpretasi terhadap hasil prediksi seperti:

- Kesimpulan
- Kelebihan Mahasiswa
- Kekurangan Mahasiswa
- Rekomendasi

---

# 📂 Struktur Project

```
student-graduation-prediction/
│
├── app.py
│
├── dataset/
│   └── mahasiswa_2010_2020_500.csv
│
├── models/
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── logistic_regression.pkl
│
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── feature_selection.py
│   ├── modeling.py
│   ├── evaluation.py
│   ├── prediction.py
│   ├── interpretation.py
│   └── utils.py
│
├── output/
│
├── requirements.txt
│
└── README.md
```

---

# 📁 Dataset

Dataset berisi lebih dari **500 data mahasiswa**.

Contoh atribut:

| Kolom |
|---------|
| Tahun_Masuk |
| Jenis_Kelamin |
| Usia_Masuk |
| Kabupaten |
| IPS1 |
| IPS2 |
| IPS3 |
| IPS4 |
| IPK_Sementara |
| SKS_Lulus |
| Jumlah_Mengulang |
| Jumlah_Cuti |
| Penghasilan_Ortu |
| Beasiswa |
| Aktif_Organisasi |
| Presensi |
| Status |

Target:

```
Status
```

Nilai:

- Lulus Tepat Waktu
- Tidak Tepat Waktu

---

# 🖥️ Tampilan Aplikasi

Menu yang tersedia:

- 🏠 Home
- 📂 Dataset
- 🧹 Data Preparation
- 📊 EDA
- 🎯 Feature Selection
- 🤖 Model Training
- 📈 Evaluation
- 🔮 Prediction
- 💡 Interpretation

---

# ⚙️ Instalasi

Clone repository

```bash
git clone https://github.com/username/student-graduation-prediction.git
```

Masuk ke folder project

```bash
cd student-graduation-prediction
```

Install dependency

```bash
pip install -r requirements.txt
```

Jalankan aplikasi

```bash
streamlit run app.py
```

---

# 📦 Library

- streamlit
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

---

# 📈 Output

Aplikasi menghasilkan:

- Dataset Setelah Preprocessing
- Visualisasi EDA
- Ranking Feature
- Model Machine Learning
- Evaluasi Model
- Confusion Matrix
- ROC Curve
- Hasil Prediksi
- Interpretasi Prediksi

---

# 📸 Screenshot

Tambahkan screenshot aplikasi pada folder berikut:

```
images/
```

Contoh:

```
images/home.png
images/eda.png
images/model.png
images/prediction.png
```

Kemudian tampilkan pada README.

---

# 🎯 Tujuan Project

Project ini dibuat sebagai implementasi Machine Learning menggunakan Streamlit dengan studi kasus prediksi kelulusan mahasiswa di Jawa Barat.

---

# 👨‍💻 Author

**Alwan Farhan**

System Engineer | Machine Learning Enthusiast

LinkedIn:

https://www.linkedin.com/

GitHub:

https://github.com/

---

# 📜 License

MIT License

Copyright (c) 2026
