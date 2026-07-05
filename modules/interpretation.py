import pandas as pd


# ======================================================
# INTERPRETASI PREDIKSI
# ======================================================

def interpret_prediction(input_data, prediction, probability=None):

    messages = []
    strengths = []
    weaknesses = []
    recommendations = []

    # ==========================
    # IPK
    # ==========================

    ipk = input_data.get("IPK_Sementara", 0)

    if ipk >= 3.50:
        strengths.append("IPK sangat baik.")
    elif ipk >= 3.00:
        messages.append("IPK berada pada kategori baik.")
    else:
        weaknesses.append("IPK masih rendah.")
        recommendations.append("Tingkatkan IPK dengan memperbaiki nilai mata kuliah.")

    # ==========================
    # PRESENSI
    # ==========================

    presensi = input_data.get("Presensi", 0)

    if presensi >= 90:
        strengths.append("Presensi sangat baik.")
    elif presensi >= 75:
        messages.append("Presensi cukup baik.")
    else:
        weaknesses.append("Presensi rendah.")
        recommendations.append("Perbaiki kehadiran di setiap perkuliahan.")

    # ==========================
    # SKS
    # ==========================

    sks = input_data.get("SKS_Lulus", 0)

    if sks >= 120:
        strengths.append("Jumlah SKS telah memenuhi target.")
    else:
        weaknesses.append("Jumlah SKS masih kurang.")
        recommendations.append("Segera selesaikan mata kuliah yang belum lulus.")

    # ==========================
    # MENGULANG
    # ==========================

    ulang = input_data.get("Jumlah_Mengulang", 0)

    if ulang == 0:
        strengths.append("Tidak memiliki mata kuliah yang diulang.")
    else:
        weaknesses.append(f"Masih mengulang {ulang} mata kuliah.")
        recommendations.append("Prioritaskan penyelesaian mata kuliah yang diulang.")

    # ==========================
    # CUTI
    # ==========================

    cuti = input_data.get("Jumlah_Cuti", 0)

    if cuti == 0:
        strengths.append("Tidak memiliki riwayat cuti.")
    else:
        weaknesses.append("Memiliki riwayat cuti.")
        recommendations.append("Susun kembali rencana studi agar masa studi tidak bertambah.")

    # ==========================
    # ORGANISASI
    # ==========================

    organisasi = input_data.get("Aktif_Organisasi", 0)

    if organisasi == 1:
        messages.append("Aktif dalam organisasi.")
    else:
        messages.append("Tidak aktif dalam organisasi.")

    # ==========================
    # BEASISWA
    # ==========================

    beasiswa = input_data.get("Beasiswa", 0)

    if beasiswa == 1:
        messages.append("Mahasiswa menerima beasiswa.")
    else:
        messages.append("Mahasiswa tidak menerima beasiswa.")

    # ==========================
    # KESIMPULAN
    # ==========================

    if prediction == 1:

        conclusion = "Mahasiswa diprediksi LULUS TEPAT WAKTU."

    else:

        conclusion = "Mahasiswa diprediksi TIDAK LULUS TEPAT WAKTU."

    # ==========================
    # TINGKAT KEYAKINAN
    # ==========================

    confidence = None

    if probability is not None:

        if probability >= 0.90:

            confidence = "Sangat Tinggi"

        elif probability >= 0.75:

            confidence = "Tinggi"

        elif probability >= 0.60:

            confidence = "Sedang"

        else:

            confidence = "Rendah"

    # ==========================
    # RETURN
    # ==========================

    return {

        "conclusion": conclusion,

        "confidence": confidence,

        "strengths": strengths,

        "weaknesses": weaknesses,

        "messages": messages,

        "recommendations": recommendations

    }


# ======================================================
# RINGKASAN HASIL
# ======================================================

def interpretation_summary(result):

    return pd.DataFrame({

        "Kategori": [

            "Kesimpulan",

            "Confidence",

            "Jumlah Kelebihan",

            "Jumlah Kekurangan",

            "Jumlah Rekomendasi"

        ],

        "Nilai": [

            result["conclusion"],

            result["confidence"],

            len(result["strengths"]),

            len(result["weaknesses"]),

            len(result["recommendations"])

        ]

    })


# ======================================================
# EXPORT
# ======================================================

def export_interpretation(result, filename):

    rows = []

    rows.append({

        "Kategori": "Kesimpulan",

        "Isi": result["conclusion"]

    })

    rows.append({

        "Kategori": "Confidence",

        "Isi": result["confidence"]

    })

    for item in result["strengths"]:

        rows.append({

            "Kategori": "Kelebihan",

            "Isi": item

        })

    for item in result["weaknesses"]:

        rows.append({

            "Kategori": "Kekurangan",

            "Isi": item

        })

    for item in result["recommendations"]:

        rows.append({

            "Kategori": "Rekomendasi",

            "Isi": item

        })

    pd.DataFrame(rows).to_csv(filename, index=False)