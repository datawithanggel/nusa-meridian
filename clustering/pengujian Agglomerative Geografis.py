
# ============================================================
# PENGUJIAN AGGLOMERATIVE CLUSTERING GEOGRAFIS
# NUSA MERIDIAN
# TAHAP 1 - PERSIAPAN DATA DAN TRANSFORMASI KOORDINAT
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import pairwise_distances


# ============================================================
# 1. KONFIGURASI PATH DAN PARAMETER
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT_DIR
    / "data"
    / "wisata_indonesia_scope_final.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "hasil"
    / "agglomerative_geografis"
    / "eksperimen"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088

RANDOM_STATE = 42

print("=" * 70)
print("PENGUJIAN AGGLOMERATIVE CLUSTERING GEOGRAFIS")
print("NUSA MERIDIAN")
print("=" * 70)


# ============================================================
# 2. MEMUAT DATASET
# ============================================================

print("\n[1] MEMUAT DATASET")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Dataset berhasil dimuat.")
print("Jumlah data awal :", len(df))
print("Jumlah kolom     :", len(df.columns))


# ============================================================
# 3. VALIDASI DATA KOORDINAT
# ============================================================

print("\n[2] VALIDASI DATA KOORDINAT")

kolom_wajib = [
    "nama_wisata",
    "kategori",
    "provinsi",
    "kota_kabupaten",
    "latitude",
    "longitude"
]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {kolom}"
        )

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

jumlah_awal = len(df)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

mask_valid = (
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
)

df = df.loc[mask_valid].reset_index(drop=True)

jumlah_valid = len(df)
jumlah_tidak_valid = jumlah_awal - jumlah_valid

print("Jumlah data awal       :", jumlah_awal)
print("Jumlah data valid      :", jumlah_valid)
print("Jumlah data tidak valid:", jumlah_tidak_valid)

if jumlah_valid < 3:
    raise ValueError(
        "Data terlalu sedikit untuk Agglomerative Clustering."
    )

print("\nValidasi koordinat berhasil.")


# ============================================================
# 4. MENGAMBIL FITUR GEOGRAFIS
# ============================================================

print("\n[3] MENYIAPKAN FITUR GEOGRAFIS")

latitude = df["latitude"].to_numpy(dtype=float)
longitude = df["longitude"].to_numpy(dtype=float)

coordinates = df[
    ["latitude", "longitude"]
].to_numpy(dtype=float)

print("Fitur yang digunakan:")
print("- Latitude")
print("- Longitude")

print("\nStatistik koordinat:")
print(
    df[["latitude", "longitude"]]
    .describe()
    .round(5)
)


# ============================================================
# 5. TRANSFORMASI KOORDINAT KE CARTESIAN 3D
# ============================================================

print("\n[4] TRANSFORMASI KOORDINAT GEOGRAFIS")

lat_rad = np.radians(latitude)
lon_rad = np.radians(longitude)

X_geo = np.column_stack([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad)
])

print("Transformasi Cartesian 3D berhasil.")
print("Jumlah data :", X_geo.shape[0])
print("Jumlah fitur:", X_geo.shape[1])
print("Fitur       : X, Y, Z")


# ============================================================
# 6. MENYIAPKAN JARAK HAVERSINE
# ============================================================

print("\n[5] MENGHITUNG MATRIKS JARAK HAVERSINE")

coordinates_rad = np.radians(coordinates)

distance_haversine = pairwise_distances(
    coordinates_rad,
    metric="haversine"
)

distance_haversine_km = (
    distance_haversine * EARTH_RADIUS_KM
)

print("Matriks jarak Haversine berhasil dibuat.")
print("Ukuran matriks:", distance_haversine.shape)
print("Satuan jarak  : Kilometer")


# ============================================================
# 7. RINGKASAN PERSIAPAN DATA
# ============================================================

print("\n" + "=" * 70)
print("RINGKASAN PERSIAPAN DATA")
print("=" * 70)

print("Jumlah destinasi :", len(df))
print("Jumlah fitur      :", X_geo.shape[1])
print("Transformasi      : Cartesian 3D")
print("Metrik evaluasi    : Haversine")
print("Radius bumi       :", EARTH_RADIUS_KM, "km")

print("\nLokasi dataset:")
print(DATA_PATH)

print("\nLokasi penyimpanan hasil:")
print(OUTPUT_DIR)

print("\nTAHAP 1 SELESAI.")


# ============================================================
# TAHAP 2 - EKSPERIMEN PARAMETER AGGLOMERATIVE
# NUSA MERIDIAN
# ============================================================

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score


print("\n" + "=" * 70)
print("TAHAP 2 - EKSPERIMEN PARAMETER AGGLOMERATIVE")
print("=" * 70)


# ============================================================
# 1. KONFIGURASI PENGUJIAN
# ============================================================

LINKAGE_METHODS = ["average", "complete", "ward"]

K_VALUES = list(range(5, 21))

print("Metode linkage :", LINKAGE_METHODS)
print("Rentang cluster:", K_VALUES)
print("Total pengujian:", len(LINKAGE_METHODS) * len(K_VALUES))


# ============================================================
# 2. MENYIAPKAN PENAMPUNG HASIL
# ============================================================

results = []
cluster_distributions = []

total_tests = len(LINKAGE_METHODS) * len(K_VALUES)
test_number = 0


# ============================================================
# 3. PENGUJIAN SETIAP KOMBINASI
# ============================================================

for linkage_method in LINKAGE_METHODS:

    for k in K_VALUES:

        test_number += 1

        print("\n" + "-" * 60)
        print(
            f"Pengujian {test_number}/{total_tests} | "
            f"Linkage={linkage_method} | K={k}"
        )
        print("-" * 60)

        model = AgglomerativeClustering(
            n_clusters=k,
            metric="euclidean",
            linkage=linkage_method
        )

        labels = model.fit_predict(X_geo)

        # Evaluasi Silhouette menggunakan Haversine
        silhouette = silhouette_score(
            distance_haversine,
            labels,
            metric="precomputed"
        )

        # Evaluasi DBI menggunakan Cartesian 3D
        dbi = davies_bouldin_score(
            X_geo,
            labels
        )

        # Distribusi anggota cluster
        cluster_sizes = np.bincount(
            labels,
            minlength=k
        )

        min_size = int(cluster_sizes.min())
        max_size = int(cluster_sizes.max())

        mean_size = float(cluster_sizes.mean())

        # Menyimpan hasil evaluasi
        results.append({
            "linkage": linkage_method,
            "k": k,
            "silhouette_haversine": silhouette,
            "davies_bouldin": dbi,
            "cluster_terkecil": min_size,
            "cluster_terbesar": max_size,
            "rata_rata_anggota": mean_size
        })

        # Menyimpan distribusi cluster
        for cluster_id, jumlah in enumerate(cluster_sizes):

            cluster_distributions.append({
                "linkage": linkage_method,
                "k": k,
                "cluster": cluster_id,
                "jumlah_destinasi": int(jumlah),
                "persentase": (
                    jumlah / len(df) * 100
                )
            })

        print(f"Silhouette Haversine : {silhouette:.6f}")
        print(f"Davies-Bouldin Index : {dbi:.6f}")
        print(f"Cluster terkecil     : {min_size}")
        print(f"Cluster terbesar     : {max_size}")


# ============================================================
# 4. MENYIMPAN HASIL PENGUJIAN
# ============================================================

results_df = pd.DataFrame(results)

distribution_df = pd.DataFrame(
    cluster_distributions
)

results_path = (
    OUTPUT_DIR / "evaluasi_agglomerative.csv"
)

distribution_path = (
    OUTPUT_DIR / "distribusi_cluster_agglomerative.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

distribution_df.to_csv(
    distribution_path,
    index=False
)


# ============================================================
# 5. RINGKASAN HASIL
# ============================================================

print("\n" + "=" * 70)
print("RINGKASAN EKSPERIMEN AGGLOMERATIVE")
print("=" * 70)

print(
    results_df.round(4).to_string(index=False)
)

print("\nFile evaluasi:")
print(results_path)

print("\nFile distribusi:")
print(distribution_path)

print("\nTAHAP 2 SELESAI.")


# ============================================================
# TAHAP 3 - ANALISIS DISTRIBUSI DAN PERSEBARAN AGGLOMERATIVE
# ============================================================

print("\n" + "=" * 70)
print("TAHAP 3 - ANALISIS DISTRIBUSI DAN PERSEBARAN GEOGRAFIS")
print("=" * 70)

import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. MENENTUKAN KANDIDAT YANG AKAN DIANALISIS
# ------------------------------------------------------------

KANDIDAT_AGGLOMERATIVE = [
    {"linkage": "ward", "k": 11},
    {"linkage": "ward", "k": 13},
    {"linkage": "average", "k": 20}
]

# Folder khusus hasil Tahap 3
OUTPUT_TAHAP_3 = (
    ROOT_DIR
    / "hasil"
    / "agglomerative_geografis"
    / "analisis_kandidat"
)

OUTPUT_TAHAP_3.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. MENJALANKAN ULANG MODEL UNTUK MENDAPATKAN LABEL CLUSTER
# ------------------------------------------------------------

hasil_ringkasan = []

for kandidat in KANDIDAT_AGGLOMERATIVE:

    linkage_method = kandidat["linkage"]
    k = kandidat["k"]

    nama_model = f"{linkage_method}_k{k}"

    print("\n" + "-" * 60)
    print(f"Menganalisis kandidat: {nama_model}")
    print("-" * 60)

    model = AgglomerativeClustering(
        n_clusters=k,
        metric="euclidean",
        linkage=linkage_method
    )

    labels = model.fit_predict(X_geo)

    # Salin data agar dataset asli tidak berubah
    df_hasil = df.copy()

    df_hasil["cluster"] = labels

    # --------------------------------------------------------
    # 3. DISTRIBUSI JUMLAH DESTINASI SETIAP CLUSTER
    # --------------------------------------------------------

    distribusi = (
        df_hasil["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    distribusi.columns = ["cluster", "jumlah_destinasi"]

    distribusi["persentase"] = (
        distribusi["jumlah_destinasi"] / len(df_hasil) * 100
    )

    distribusi["model"] = nama_model

    print("\nDistribusi Cluster:")
    print(distribusi.to_string(index=False))

    # --------------------------------------------------------
    # 4. PROFIL GEOGRAFIS DAN KARAKTERISTIK CLUSTER
    # --------------------------------------------------------

    profil_cluster = []

    for cluster_id, kelompok in df_hasil.groupby("cluster"):

        profil = {
            "cluster": cluster_id,
            "jumlah_destinasi": len(kelompok),
            "persentase": len(kelompok) / len(df_hasil) * 100,
            "latitude_rata_rata": kelompok["latitude"].mean(),
            "longitude_rata_rata": kelompok["longitude"].mean(),
            "jumlah_provinsi": kelompok["provinsi"].nunique(),
            "provinsi_terbanyak": (
                kelompok["provinsi"].value_counts().head(3).to_dict()
            ),
            "kategori_terbanyak": (
                kelompok["kategori"].value_counts().head(3).to_dict()
            )
        }

        profil_cluster.append(profil)

    df_profil = pd.DataFrame(profil_cluster)

    print("\nProfil Cluster:")
    print(df_profil.to_string(index=False))

    # --------------------------------------------------------
    # 5. MENYIMPAN HASIL DATA DAN PROFIL
    # --------------------------------------------------------

    df_hasil.to_csv(
        OUTPUT_TAHAP_3 / f"hasil_{nama_model}.csv",
        index=False
    )

    distribusi.to_csv(
        OUTPUT_TAHAP_3 / f"distribusi_{nama_model}.csv",
        index=False
    )

    df_profil.to_csv(
        OUTPUT_TAHAP_3 / f"profil_{nama_model}.csv",
        index=False
    )

    # --------------------------------------------------------
    # 6. VISUALISASI PERSEBARAN GEOGRAFIS
    # --------------------------------------------------------

    plt.figure(figsize=(12, 7))

    scatter = plt.scatter(
        df_hasil["longitude"],
        df_hasil["latitude"],
        c=df_hasil["cluster"],
        cmap="tab20",
        s=25,
        alpha=0.8
    )

    plt.colorbar(scatter, label="Cluster")

    plt.title(
        f"Persebaran Geografis Agglomerative - {nama_model.upper()}",
        fontsize=13
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_TAHAP_3 / f"visualisasi_{nama_model}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # 7. RINGKASAN HASIL KANDIDAT
    # --------------------------------------------------------

    hasil_ringkasan.append({
        "model": nama_model,
        "linkage": linkage_method,
        "jumlah_cluster": k,
        "cluster_terkecil": distribusi["jumlah_destinasi"].min(),
        "cluster_terbesar": distribusi["jumlah_destinasi"].max(),
        "rata_rata_anggota_cluster": distribusi["jumlah_destinasi"].mean(),
        "jumlah_cluster_berisi_kurang_dari_5_destinasi": (
            distribusi["jumlah_destinasi"] < 5
        ).sum()
    })


# ------------------------------------------------------------
# 8. MENYIMPAN RINGKASAN PERBANDINGAN KANDIDAT
# ------------------------------------------------------------

df_ringkasan = pd.DataFrame(hasil_ringkasan)

df_ringkasan.to_csv(
    OUTPUT_TAHAP_3 / "ringkasan_kandidat_agglomerative.csv",
    index=False
)

print("\n" + "=" * 70)
print("RINGKASAN PERBANDINGAN KANDIDAT")
print("=" * 70)

print(df_ringkasan.to_string(index=False))

print("\n" + "=" * 70)
print("TAHAP 3 SELESAI")
print("=" * 70)

print(f"\nSeluruh hasil tersimpan di:")
print(OUTPUT_TAHAP_3)


# ============================================================
# TAHAP 4 - PEMERIKSAAN DATA HASIL K-MEANS K=11
# ============================================================

print("\n" + "=" * 70)
print("TAHAP 4 - PEMERIKSAAN DATA K-MEANS K=11")
print("=" * 70)

PATH_KMEANS = (
    ROOT_DIR
    / "hasil"
    / "kmeans_geografis_final"
    / "model_final"
    / "hasil_kmeans_k11.csv"
)

df_kmeans = pd.read_csv(PATH_KMEANS)

print("\nUkuran dataset K-Means:")
print(df_kmeans.shape)

print("\nDaftar kolom:")
print(df_kmeans.columns.tolist())

print("\nLima baris pertama:")
print(df_kmeans.head().to_string(index=False))

print("\nJumlah data:")
print(len(df_kmeans))

print("\nPemeriksaan selesai.")


# ============================================================
# TAHAP 4A - PERBANDINGAN K-MEANS DAN AGGLOMERATIVE WARD
# ============================================================

from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score
)
from scipy.optimize import linear_sum_assignment

print("\n" + "=" * 70)
print("TAHAP 4A - PERBANDINGAN K-MEANS K=11 DAN WARD K=11")
print("=" * 70)

# ------------------------------------------------------------
# 1. MENENTUKAN IDENTITAS DESTINASI
# ------------------------------------------------------------

KOLOM_IDENTITAS = [
    "nama_wisata",
    "latitude",
    "longitude",
    "alamat"
]

# Periksa kolom yang dibutuhkan
kolom_wajib = KOLOM_IDENTITAS + ["cluster"]

for kolom in kolom_wajib:
    if kolom not in df_kmeans.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan pada data K-Means."
        )

for kolom in KOLOM_IDENTITAS:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan pada dataset utama."
        )

# ------------------------------------------------------------
# 2. MEMBENTUK ULANG LABEL AGGLOMERATIVE WARD K=11
# ------------------------------------------------------------

model_ward_k11 = AgglomerativeClustering(
    n_clusters=11,
    metric="euclidean",
    linkage="ward"
)

labels_ward = model_ward_k11.fit_predict(X_geo)

df_ward = df[KOLOM_IDENTITAS].copy()
df_ward["cluster_ward"] = labels_ward

df_kmeans_perbandingan = df_kmeans[
    KOLOM_IDENTITAS + ["cluster"]
].copy()

df_kmeans_perbandingan = df_kmeans_perbandingan.rename(
    columns={"cluster": "cluster_kmeans"}
)

# ------------------------------------------------------------
# 3. MEMERIKSA IDENTITAS DATA
# ------------------------------------------------------------

print("\nPemeriksaan duplikasi identitas...")

duplikat_ward = df_ward.duplicated(
    subset=KOLOM_IDENTITAS
).sum()

duplikat_kmeans = df_kmeans_perbandingan.duplicated(
    subset=KOLOM_IDENTITAS
).sum()

print(f"Duplikasi data Ward   : {duplikat_ward}")
print(f"Duplikasi data K-Means: {duplikat_kmeans}")

if duplikat_ward > 0 or duplikat_kmeans > 0:
    raise ValueError(
        "Ditemukan identitas destinasi duplikat. "
        "Pencocokan harus diperiksa sebelum perbandingan."
    )

# ------------------------------------------------------------
# 4. MENCOCOKKAN DATA KEDUA MODEL
# ------------------------------------------------------------

df_perbandingan = pd.merge(
    df_kmeans_perbandingan,
    df_ward,
    on=KOLOM_IDENTITAS,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

print("\nHasil pencocokan data:")
print(df_perbandingan["_merge"].value_counts())

if not (df_perbandingan["_merge"] == "both").all():
    raise ValueError(
        "Data kedua model belum cocok seluruhnya. "
        "Periksa identitas destinasi sebelum melanjutkan."
    )

df_perbandingan = df_perbandingan.drop(
    columns=["_merge"]
)

df_perbandingan["cluster_kmeans"] = (
    df_perbandingan["cluster_kmeans"].astype(int)
)

df_perbandingan["cluster_ward"] = (
    df_perbandingan["cluster_ward"].astype(int)
)

print(f"\nJumlah destinasi yang dibandingkan: {len(df_perbandingan)}")

# ------------------------------------------------------------
# 5. MENGHITUNG ARI DAN AMI
# ------------------------------------------------------------

ari = adjusted_rand_score(
    df_perbandingan["cluster_kmeans"],
    df_perbandingan["cluster_ward"]
)

ami = adjusted_mutual_info_score(
    df_perbandingan["cluster_kmeans"],
    df_perbandingan["cluster_ward"]
)

print("\n" + "-" * 60)
print("METRIK KESESUAIAN HASIL CLUSTERING")
print("-" * 60)

print(f"Adjusted Rand Index (ARI): {ari:.6f}")
print(f"Adjusted Mutual Info (AMI): {ami:.6f}")

# ------------------------------------------------------------
# 6. MEMBUAT TABEL PERBANDINGAN ANGGOTA CLUSTER
# ------------------------------------------------------------

tabel_perbandingan = pd.crosstab(
    df_perbandingan["cluster_kmeans"],
    df_perbandingan["cluster_ward"],
    rownames=["Cluster K-Means"],
    colnames=["Cluster Ward"]
)

print("\nTabel perbandingan anggota cluster:")
print(tabel_perbandingan.to_string())

# ------------------------------------------------------------
# 7. MENGHITUNG KECOCOKAN SETELAH PENYESUAIAN LABEL
# ------------------------------------------------------------

# Nomor cluster pada algoritma berbeda tidak harus sama.
# Karena itu, label disejajarkan berdasarkan jumlah anggota
# yang paling banyak beririsan.

baris, kolom = linear_sum_assignment(
    -tabel_perbandingan.to_numpy()
)

jumlah_cocok = tabel_perbandingan.to_numpy()[
    baris, kolom
].sum()

persentase_cocok = (
    jumlah_cocok / len(df_perbandingan) * 100
)

print("\n" + "-" * 60)
print("KECOCOKAN LABEL SETELAH PENYESUAIAN")
print("-" * 60)

print(f"Jumlah anggota yang cocok : {jumlah_cocok}")
print(f"Persentase kecocokan      : {persentase_cocok:.2f}%")

# ------------------------------------------------------------
# 8. MENYIMPAN HASIL PERBANDINGAN
# ------------------------------------------------------------

OUTPUT_TAHAP_4 = (
    ROOT_DIR
    / "hasil"
    / "agglomerative_geografis"
    / "perbandingan_kmeans_ward"
)

OUTPUT_TAHAP_4.mkdir(parents=True, exist_ok=True)

df_perbandingan.to_csv(
    OUTPUT_TAHAP_4 / "perbandingan_label_kmeans_ward.csv",
    index=False
)

tabel_perbandingan.to_csv(
    OUTPUT_TAHAP_4 / "matriks_perbandingan_cluster.csv"
)

ringkasan_perbandingan = pd.DataFrame([{
    "jumlah_destinasi": len(df_perbandingan),
    "jumlah_cluster_kmeans": df_perbandingan[
        "cluster_kmeans"
    ].nunique(),
    "jumlah_cluster_ward": df_perbandingan[
        "cluster_ward"
    ].nunique(),
    "adjusted_rand_index": ari,
    "adjusted_mutual_info": ami,
    "jumlah_cocok_setelah_penyesuaian": jumlah_cocok,
    "persentase_cocok_setelah_penyesuaian": persentase_cocok
}])

ringkasan_perbandingan.to_csv(
    OUTPUT_TAHAP_4 / "ringkasan_perbandingan_kmeans_ward.csv",
    index=False
)

print("\n" + "=" * 70)
print("TAHAP 4A SELESAI")
print("=" * 70)

print("\nRingkasan:")
print(ringkasan_perbandingan.to_string(index=False))

print(f"\nHasil tersimpan di: {OUTPUT_TAHAP_4}")



# ============================================================
# TAHAP 4B - ANALISIS DESTINASI DENGAN CLUSTER BERBEDA
# ============================================================

print("\n" + "=" * 70)
print("TAHAP 4B - ANALISIS PERBEDAAN ANGGOTA CLUSTER")
print("=" * 70)

# Pasangan label cluster yang sudah dicocokkan
pasangan_cocok = set(zip(baris.tolist(), kolom.tolist()))

# Mengidentifikasi pasangan cluster yang cocok
df_perbandingan["pasangan_cocok"] = [
    (kmeans_id, ward_id) in pasangan_cocok
    for kmeans_id, ward_id in zip(
        df_perbandingan["cluster_kmeans"],
        df_perbandingan["cluster_ward"]
    )
]

# Mengambil destinasi yang berbeda
df_berbeda = df_perbandingan[
    ~df_perbandingan["pasangan_cocok"]
].copy()

# Menambahkan informasi provinsi dan kabupaten/kota
df_berbeda = df_berbeda.merge(
    df[
        KOLOM_IDENTITAS + ["provinsi", "kota_kabupaten", "kategori"]
    ],
    on=KOLOM_IDENTITAS,
    how="left",
    validate="one_to_one"
)

kolom_tampilan = [
    "nama_wisata",
    "provinsi",
    "kota_kabupaten",
    "kategori",
    "cluster_kmeans",
    "cluster_ward"
]

print(f"\nJumlah destinasi berbeda: {len(df_berbeda)}")

print("\nDaftar destinasi yang berbeda:")
print(
    df_berbeda[kolom_tampilan]
    .to_string(index=False)
)

# Menyimpan hasil pemeriksaan
df_berbeda[kolom_tampilan].to_csv(
    OUTPUT_TAHAP_4 / "destinasi_dengan_cluster_berbeda.csv",
    index=False
)

print("\nHasil disimpan:")
print(
    OUTPUT_TAHAP_4
    / "destinasi_dengan_cluster_berbeda.csv"
)

print("\n" + "=" * 70)
print("TAHAP 4B SELESAI")
print("=" * 70)



# ============================================================
# TAHAP 4C - PEMERIKSAAN KEDekATAN GEOGRAFIS
# K-MEANS K=11 VS AGGLOMERATIVE WARD K=11
# ============================================================

from sklearn.metrics import pairwise_distances

print("\n" + "=" * 70)
print("TAHAP 4C - PEMERIKSAAN KEDekATAN GEOGRAFIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. MENYIAPKAN DATA DAN LABEL KEDUA MODEL
# ------------------------------------------------------------

# Menggunakan urutan dataset utama sebagai referensi
df_analisis = df.copy().reset_index(drop=True)

df_analisis["cluster_ward"] = labels_ward

# Mengambil label K-Means berdasarkan identitas destinasi
df_label_kmeans = df_kmeans[
    KOLOM_IDENTITAS + ["cluster"]
].copy()

df_label_kmeans = df_label_kmeans.rename(
    columns={"cluster": "cluster_kmeans"}
)

df_analisis = df_analisis.merge(
    df_label_kmeans,
    on=KOLOM_IDENTITAS,
    how="left",
    validate="one_to_one"
)

# Memastikan seluruh label tersedia
if df_analisis["cluster_kmeans"].isna().any():
    raise ValueError("Terdapat label K-Means yang tidak ditemukan.")

df_analisis["cluster_kmeans"] = (
    df_analisis["cluster_kmeans"].astype(int)
)

# ------------------------------------------------------------
# 2. MENGAMBIL TUJUH DESTINASI YANG BERBEDA
# ------------------------------------------------------------

nama_destinasi_berbeda = df_berbeda["nama_wisata"].tolist()

df_target = df_analisis[
    df_analisis["nama_wisata"].isin(nama_destinasi_berbeda)
].copy()

if len(df_target) != len(df_berbeda):
    raise ValueError(
        "Jumlah destinasi target tidak sesuai. Periksa identitas data."
    )

print(f"\nJumlah destinasi yang diperiksa: {len(df_target)}")

# ------------------------------------------------------------
# 3. MENGHITUNG MATRIKS JARAK HAVERSINE
# ------------------------------------------------------------

koordinat_rad = np.radians(
    df_analisis[["latitude", "longitude"]].to_numpy()
)

matriks_jarak = pairwise_distances(
    koordinat_rad,
    metric="haversine"
) * EARTH_RADIUS_KM

# ------------------------------------------------------------
# 4. MENGHITUNG JARAK KE CENTROID SETIAP CLUSTER
# ------------------------------------------------------------

def hitung_centroid_geografis(data, label_column):

    centroid_dict = {}

    for cluster_id, kelompok in data.groupby(label_column):

        indeks = kelompok.index.to_numpy()

        # Rata-rata koordinat Cartesian pada bola satuan
        centroid = X_geo[indeks].mean(axis=0)

        # Normalisasi agar menjadi vektor satuan
        norma = np.linalg.norm(centroid)

        if norma == 0:
            raise ValueError(
                f"Centroid cluster {cluster_id} tidak valid."
            )

        centroid_dict[cluster_id] = centroid / norma

    return centroid_dict


centroid_kmeans = hitung_centroid_geografis(
    df_analisis,
    "cluster_kmeans"
)

centroid_ward = hitung_centroid_geografis(
    df_analisis,
    "cluster_ward"
)


def jarak_ke_centroid(indeks_data, centroid):

    titik = X_geo[indeks_data]

    cosine = np.clip(
        np.dot(titik, centroid),
        -1.0,
        1.0
    )

    sudut = np.arccos(cosine)

    return sudut * EARTH_RADIUS_KM


hasil_centroid = []

for indeks in df_target.index:

    baris = df_analisis.loc[indeks]

    id_kmeans = int(baris["cluster_kmeans"])
    id_ward = int(baris["cluster_ward"])

    jarak_kmeans = jarak_ke_centroid(
        indeks,
        centroid_kmeans[id_kmeans]
    )

    jarak_ward = jarak_ke_centroid(
        indeks,
        centroid_ward[id_ward]
    )

    hasil_centroid.append({
        "nama_wisata": baris["nama_wisata"],
        "provinsi": baris["provinsi"],
        "cluster_kmeans": id_kmeans,
        "jarak_centroid_kmeans_km": float(jarak_kmeans),
        "cluster_ward": id_ward,
        "jarak_centroid_ward_km": float(jarak_ward)
    })


df_centroid = pd.DataFrame(hasil_centroid)

print("\nJARAK DESTINASI KE CENTROID CLUSTER:")
print(df_centroid.round(3).to_string(index=False))

# ------------------------------------------------------------
# 5. MENCARI LIMA TETANGGA GEOGRAFIS TERDEKAT
# ------------------------------------------------------------

hasil_tetangga = []

for indeks in df_target.index:

    jarak = matriks_jarak[indeks].copy()

    # Menghilangkan jarak ke dirinya sendiri
    jarak[indeks] = np.inf

    indeks_terdekat = np.argsort(jarak)[:5]

    destinasi = df_analisis.loc[indeks]

    for urutan, indeks_tetangga in enumerate(
        indeks_terdekat, start=1
    ):

        tetangga = df_analisis.loc[indeks_tetangga]

        hasil_tetangga.append({
            "destinasi": destinasi["nama_wisata"],
            "provinsi": destinasi["provinsi"],
            "cluster_kmeans": int(
                destinasi["cluster_kmeans"]
            ),
            "cluster_ward": int(
                destinasi["cluster_ward"]
            ),
            "urutan_tetangga": urutan,
            "nama_tetangga": tetangga["nama_wisata"],
            "provinsi_tetangga": tetangga["provinsi"],
            "jarak_km": float(
                jarak[indeks_tetangga]
            ),
            "cluster_kmeans_tetangga": int(
                tetangga["cluster_kmeans"]
            ),
            "cluster_ward_tetangga": int(
                tetangga["cluster_ward"]
            )
        })


df_tetangga = pd.DataFrame(hasil_tetangga)

print("\nLIMA TETANGGA TERDEKAT SETIAP DESTINASI:")
print(df_tetangga.round(3).to_string(index=False))

# ------------------------------------------------------------
# 6. MERINGKAS KECOCOKAN LABEL TETANGGA
# ------------------------------------------------------------

ringkasan_tetangga = []

for nama, kelompok in df_tetangga.groupby("destinasi"):

    label_kmeans = kelompok["cluster_kmeans"].iloc[0]
    label_ward = kelompok["cluster_ward"].iloc[0]

    cocok_kmeans = (
        kelompok["cluster_kmeans_tetangga"]
        == label_kmeans
    ).sum()

    cocok_ward = (
        kelompok["cluster_ward_tetangga"]
        == label_ward
    ).sum()

    ringkasan_tetangga.append({
        "destinasi": nama,
        "tetangga_satu_cluster_kmeans": cocok_kmeans,
        "tetangga_satu_cluster_ward": cocok_ward,
        "jumlah_tetangga_diperiksa": len(kelompok)
    })


df_ringkasan_tetangga = pd.DataFrame(
    ringkasan_tetangga
)

print("\nRINGKASAN KECOCOKAN TETANGGA:")
print(df_ringkasan_tetangga.to_string(index=False))

# ------------------------------------------------------------
# 7. MENYIMPAN HASIL
# ------------------------------------------------------------

df_centroid.to_csv(
    OUTPUT_TAHAP_4 / "jarak_centroid_tujuh_destinasi.csv",
    index=False
)

df_tetangga.to_csv(
    OUTPUT_TAHAP_4 / "lima_tetangga_terdekat.csv",
    index=False
)

df_ringkasan_tetangga.to_csv(
    OUTPUT_TAHAP_4 / "ringkasan_tetangga_geografis.csv",
    index=False
)

print("\n" + "=" * 70)
print("TAHAP 4C SELESAI")
print("=" * 70)

print(f"\nSeluruh hasil disimpan di: {OUTPUT_TAHAP_4}")



# ============================================================
# TAHAP 5 - EVALUASI KONSISTENSI GEOGRAFIS SELURUH DESTINASI
# K-MEANS K=11 VS AGGLOMERATIVE WARD K=11
# ============================================================

print("\n" + "=" * 70)
print("TAHAP 5 - EVALUASI KONSISTENSI GEOGRAFIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. MENENTUKAN VARIASI JUMLAH TETANGGA
# ------------------------------------------------------------

NILAI_K_TETANGGA = [5, 10, 15]

# ------------------------------------------------------------
# 2. MEMASTIKAN DATA DAN LABEL MODEL
# ------------------------------------------------------------

df_evaluasi = df_analisis.copy().reset_index(drop=True)

labels_kmeans = df_evaluasi[
    "cluster_kmeans"
].to_numpy()

labels_ward = df_evaluasi[
    "cluster_ward"
].to_numpy()

jumlah_data = len(df_evaluasi)

print(f"\nJumlah destinasi: {jumlah_data}")
print(f"Jumlah cluster K-Means: {len(np.unique(labels_kmeans))}")
print(f"Jumlah cluster Ward: {len(np.unique(labels_ward))}")

# ------------------------------------------------------------
# 3. MENGHITUNG MATRIKS JARAK HAVERSINE
# ------------------------------------------------------------

koordinat_rad = np.radians(
    df_evaluasi[
        ["latitude", "longitude"]
    ].to_numpy()
)

distance_matrix = pairwise_distances(
    koordinat_rad,
    metric="haversine"
) * EARTH_RADIUS_KM

# Jarak ke diri sendiri tidak diperhitungkan
np.fill_diagonal(distance_matrix, np.inf)

# ------------------------------------------------------------
# 4. MENENTUKAN TETANGGA TERDEKAT
# ------------------------------------------------------------

jumlah_k_maksimal = max(NILAI_K_TETANGGA)

indeks_tetangga = np.argsort(
    distance_matrix,
    axis=1
)[:, :jumlah_k_maksimal]

# ------------------------------------------------------------
# 5. MENGHITUNG KONSISTENSI GEOGRAFIS
# ------------------------------------------------------------

hasil_evaluasi = []
hasil_detail = []

for k_tetangga in NILAI_K_TETANGGA:

    print("\n" + "-" * 60)
    print(f"Evaluasi dengan {k_tetangga} tetangga terdekat")
    print("-" * 60)

    tetangga_k = indeks_tetangga[:, :k_tetangga]

    # Label tetangga untuk masing-masing algoritma
    label_tetangga_kmeans = labels_kmeans[tetangga_k]
    label_tetangga_ward = labels_ward[tetangga_k]

    # Apakah tetangga memiliki cluster yang sama
    cocok_kmeans = (
        label_tetangga_kmeans == labels_kmeans[:, None]
    )

    cocok_ward = (
        label_tetangga_ward == labels_ward[:, None]
    )

    # Proporsi tetangga dalam cluster yang sama
    skor_kmeans = cocok_kmeans.mean(axis=1)
    skor_ward = cocok_ward.mean(axis=1)

    # Rata-rata keseluruhan
    rata_kmeans = skor_kmeans.mean() * 100
    rata_ward = skor_ward.mean() * 100

    selisih = rata_ward - rata_kmeans

    print(f"K-Means : {rata_kmeans:.2f}%")
    print(f"Ward    : {rata_ward:.2f}%")
    print(f"Selisih : {selisih:+.2f} poin persentase")

    if selisih > 0:
        print("Hasil sementara: Ward lebih konsisten secara lokal.")
    elif selisih < 0:
        print("Hasil sementara: K-Means lebih konsisten secara lokal.")
    else:
        print("Hasil sementara: Kedua model memiliki nilai sama.")

    hasil_evaluasi.append({
        "jumlah_tetangga": k_tetangga,
        "konsistensi_kmeans_persen": rata_kmeans,
        "konsistensi_ward_persen": rata_ward,
        "selisih_ward_kmeans_poin": selisih
    })

    # Simpan skor setiap destinasi
    for indeks in range(jumlah_data):

        hasil_detail.append({
            "nama_wisata": df_evaluasi.loc[
                indeks, "nama_wisata"
            ],
            "provinsi": df_evaluasi.loc[
                indeks, "provinsi"
            ],
            "cluster_kmeans": labels_kmeans[indeks],
            "cluster_ward": labels_ward[indeks],
            "jumlah_tetangga": k_tetangga,
            "konsistensi_kmeans_persen": (
                skor_kmeans[indeks] * 100
            ),
            "konsistensi_ward_persen": (
                skor_ward[indeks] * 100
            )
        })


# ------------------------------------------------------------
# 6. MEMBUAT TABEL RINGKASAN
# ------------------------------------------------------------

df_hasil_evaluasi = pd.DataFrame(hasil_evaluasi)

print("\n" + "=" * 70)
print("RINGKASAN KONSISTENSI GEOGRAFIS")
print("=" * 70)

print(
    df_hasil_evaluasi.round(3).to_string(index=False)
)

# ------------------------------------------------------------
# 7. ANALISIS PER CLUSTER
# ------------------------------------------------------------

df_detail = pd.DataFrame(hasil_detail)

for k_tetangga in NILAI_K_TETANGGA:

    df_k = df_detail[
        df_detail["jumlah_tetangga"] == k_tetangga
    ]

    ringkasan_cluster = df_k.groupby(
        "cluster_kmeans"
    ).agg(
        jumlah_destinasi=("nama_wisata", "count"),
        konsistensi_kmeans=(
            "konsistensi_kmeans_persen", "mean"
        ),
        konsistensi_ward=(
            "konsistensi_ward_persen", "mean"
        )
    ).reset_index()

    print(
        f"\nKonsistensi berdasarkan cluster K-Means "
        f"(k tetangga={k_tetangga}):"
    )

    print(
        ringkasan_cluster.round(2).to_string(index=False)
    )


# ------------------------------------------------------------
# 8. MENYIMPAN HASIL PENGUJIAN
# ------------------------------------------------------------

OUTPUT_TAHAP_5 = (
    ROOT_DIR
    / "hasil"
    / "agglomerative_geografis"
    / "evaluasi_konsistensi_geografis"
)

OUTPUT_TAHAP_5.mkdir(
    parents=True,
    exist_ok=True
)

df_hasil_evaluasi.to_csv(
    OUTPUT_TAHAP_5 / "ringkasan_konsistensi_geografis.csv",
    index=False
)

df_detail.to_csv(
    OUTPUT_TAHAP_5 / "detail_konsistensi_565_destinasi.csv",
    index=False
)

# ------------------------------------------------------------
# 9. VISUALISASI PERBANDINGAN
# ------------------------------------------------------------

x = np.arange(len(NILAI_K_TETANGGA))
lebar = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - lebar / 2,
    df_hasil_evaluasi[
        "konsistensi_kmeans_persen"
    ],
    lebar,
    label="K-Means K=11"
)

plt.bar(
    x + lebar / 2,
    df_hasil_evaluasi[
        "konsistensi_ward_persen"
    ],
    lebar,
    label="Agglomerative Ward K=11"
)

plt.xticks(
    x,
    [f"k={k}" for k in NILAI_K_TETANGGA]
)

plt.ylabel("Konsistensi Geografis (%)")
plt.xlabel("Jumlah Tetangga Terdekat")
plt.title("Perbandingan Konsistensi Geografis K-Means dan Ward")

plt.ylim(0, 100)
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUTPUT_TAHAP_5 / "perbandingan_konsistensi_geografis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n" + "=" * 70)
print("TAHAP 5 SELESAI")
print("=" * 70)

print(f"\nSeluruh hasil tersimpan di:")
print(OUTPUT_TAHAP_5)
