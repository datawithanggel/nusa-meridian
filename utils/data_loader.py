from pathlib import Path

import pandas as pd
import streamlit as st


# =====================================================
# LOKASI DIREKTORI
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "hasil"


# =====================================================
# DATASET UTAMA
# =====================================================

DATASET_PATH = DATA_DIR / "wisata_indonesia_scope_final.csv"

REQUIRED_COLUMNS = [
    "kategori",
    "nama_wisata",
    "latitude",
    "longitude",
    "alamat",
    "provinsi",
    "kota_kabupaten",
    "nama_lengkap",
    "deskripsi",
    "path",
    "path_gambar",
]


# =====================================================
# HASIL CLUSTERING FINAL
# =====================================================

CLUSTER_FILES = {
    "cluster_kmeans": {
        "path": RESULT_DIR / "kmeans_geografis_final" / "model_final" / "hasil_kmeans_k11.csv",
        "column": "cluster",
    },
    "cluster_dbscan": {
        "path": RESULT_DIR / "dbscan_geografis" / "model_final" / "hasil_dbscan_final.csv",
        "column": "cluster",
    },
    "cluster_agglomerative": {
        "path": RESULT_DIR / "agglomerative_geografis" / "analisis_kandidat" / "hasil_ward_k11.csv",
        "column": "cluster",
    },
    "cluster_optics": {
        "path": RESULT_DIR / "optics_geografis" / "optics_kandidat_C.csv",
        "column": "cluster_optics",
    },
}


# =====================================================
# NORMALISASI DATA DESTINASI
# =====================================================

def normalize_destination_key(df):

    result = df.copy()

    required = ["nama_wisata", "latitude", "longitude"]

    missing = [col for col in required if col not in result.columns]

    if missing:
        raise ValueError(
            f"Kolom pencocokan tidak ditemukan: {missing}"
        )

    result["nama_wisata"] = (
        result["nama_wisata"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    result["latitude"] = pd.to_numeric(
        result["latitude"], errors="coerce"
    ).round(6)

    result["longitude"] = pd.to_numeric(
        result["longitude"], errors="coerce"
    ).round(6)

    if result[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Ditemukan koordinat kosong atau tidak valid.")

    result["_key"] = (
        result["nama_wisata"]
        + "|"
        + result["latitude"].map(lambda x: f"{x:.6f}")
        + "|"
        + result["longitude"].map(lambda x: f"{x:.6f}")
    )

    return result


# =====================================================
# MEMUAT DATASET UTAMA
# =====================================================

def load_base_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom dataset tidak lengkap: {missing}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    for col in ["latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[["latitude", "longitude"]].isna().any().any():
        raise ValueError(
            "Dataset memiliki koordinat kosong atau tidak valid."
        )

    if df["nama_wisata"].isna().any():
        raise ValueError(
            "Dataset memiliki nama destinasi kosong."
        )

    df = normalize_destination_key(df)

    if df["_key"].duplicated().any():
        raise ValueError(
            "Terdapat destinasi duplikat pada dataset utama."
        )

    return df.reset_index(drop=True)


# =====================================================
# MENGGABUNGKAN HASIL CLUSTERING
# =====================================================

def merge_cluster_result(base_df, config, output_column):

    path = config["path"]
    source_column = config["column"]

    if not path.exists():
        raise FileNotFoundError(
            f"File hasil clustering tidak ditemukan: {path}"
        )

    result = pd.read_csv(path)

    required = [
        "nama_wisata",
        "latitude",
        "longitude",
        source_column,
    ]

    missing = [
        col for col in required
        if col not in result.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom hasil clustering {path.name} tidak lengkap: {missing}"
        )

    result = result[required].copy()
    result = normalize_destination_key(result)

    if result["_key"].duplicated().any():
        raise ValueError(
            f"Terdapat destinasi duplikat pada {path.name}."
        )

    if result[source_column].isna().any():
        raise ValueError(
            f"Terdapat label cluster kosong pada {path.name}."
        )

    result = result[["_key", source_column]].rename(
        columns={source_column: output_column}
    )

    merged = base_df.merge(
        result,
        on="_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{int(unmatched.sum())} destinasi tidak cocok "
            f"dengan hasil clustering {path.name}."
        )

    return merged.drop(columns=["_merge"])


# =====================================================
# MEMUAT SELURUH DATA UNTUK APLIKASI
# =====================================================

@st.cache_data(show_spinner="Memuat dataset NUSA MERIDIAN...")
def load_tourism_data():

    df = load_base_dataset()

    for output_column, config in CLUSTER_FILES.items():

        df = merge_cluster_result(
            base_df=df,
            config=config,
            output_column=output_column,
        )

    df = df.drop(columns=["_key"], errors="ignore")

    return df.reset_index(drop=True)


# =====================================================
# RINGKASAN DATASET
# =====================================================

def get_dataset_summary(df):

    if df is None or df.empty:
        return {
            "destinations": 0,
            "categories": 0,
            "provinces": 0,
            "cities": 0,
        }

    return {
        "destinations": len(df),
        "categories": df["kategori"].nunique(),
        "provinces": df["provinsi"].nunique(),
        "cities": df["kota_kabupaten"].nunique(),
    }
