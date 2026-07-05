import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pandas.api.types import is_numeric_dtype


REQUIRED_COLUMNS = [
    "Tahun_Masuk",
    "Jenis_Kelamin",
    "Usia_Masuk",
    "Kabupaten",
    "IPS1",
    "IPS2",
    "IPS3",
    "IPS4",
    "IPK_Sementara",
    "SKS_Lulus",
    "Jumlah_Mengulang",
    "Jumlah_Cuti",
    "Penghasilan_Ortu",
    "Beasiswa",
    "Aktif_Organisasi",
    "Presensi",
    "Status"
]


# ==========================
# LOAD DATASET
# ==========================

def load_dataset(file):
    return pd.read_csv(file)


# ==========================
# VALIDASI DATASET
# ==========================

def validate_dataset(df):

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]

    if len(missing) > 0:
        raise ValueError(
            f"Kolom berikut belum tersedia:\n{missing}"
        )

    return True


# ==========================
# PREPROCESSING
# ==========================

def preprocess_data(df):

    df = df.copy()

    info = {}

    info["shape_awal"] = df.shape

    # -----------------------
    # Hapus NIM
    # -----------------------

    if "NIM" in df.columns:
        df = df.drop(columns=["NIM"])

    # -----------------------
    # Duplicate
    # -----------------------

    duplicate = df.duplicated().sum()

    df = df.drop_duplicates()

    info["duplicate"] = duplicate

    # -----------------------
    # Missing Value
    # -----------------------

    missing_before = df.isnull().sum().sum()

    for col in df.columns:

        if is_numeric_dtype(df[col]):

            df[col] = df[col].fillna(
                df[col].median()
            )

        else:

            mode = df[col].mode()

            if len(mode) > 0:
                df[col] = df[col].fillna(mode[0])
            else:
                df[col] = df[col].fillna("Tidak Diketahui")

    missing_after = df.isnull().sum().sum()

    info["missing_before"] = missing_before
    info["missing_after"] = missing_after

    # -----------------------
    # Encoding
    # -----------------------

    encoders = {}

    categorical = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    if "Status" in categorical:
        categorical.remove("Status")

    for col in categorical:

        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(
            df[col].astype(str)
        )

        encoders[col] = encoder

    # Target

    target_encoder = LabelEncoder()

    df["Status"] = target_encoder.fit_transform(
        df["Status"].astype(str)
    )

    # -----------------------
    # Split Feature Target
    # -----------------------

    X = df.drop(columns=["Status"])

    y = df["Status"]

    feature_names = X.columns.tolist()

    # -----------------------
    # Scaling
    # -----------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=feature_names
    )

    # -----------------------
    # Train Test Split
    # -----------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    info["shape_akhir"] = df.shape

    return {

        "clean_df": df,

        "X": X_scaled,

        "y": y,

        "X_train": X_train,

        "X_test": X_test,

        "y_train": y_train,

        "y_test": y_test,

        "feature_names": feature_names,

        "scaler": scaler,

        "encoders": encoders,

        "target_encoder": target_encoder,

        "info": info

    }