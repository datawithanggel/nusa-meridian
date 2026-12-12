
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    pairwise_distances
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FILE_INPUT = os.path.join(
    BASE_DIR,
    "data",
    "wisata_indonesia_scope_final.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "hasil",
    "kmeans_geografis_final"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

K_MIN = 2
K_MAX = 20

RANDOM_STATE = 42
N_INIT = 20

EARTH_RADIUS_KM = 6371.0088

print("=" * 75)
print("PENGUJIAN K-MEANS GEOGRAFIS - NUSA MERIDIAN")
print("=" * 75)


# ============================================================
# 2. MEMUAT DAN MEMBERSIHKAN DATASET
# ============================================================

print("\n[1] MEMUAT DATASET")

if not os.path.exists(FILE_INPUT):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_INPUT}"
    )

df = pd.read_csv(FILE_INPUT)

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
            f"Kolom '{kolom}' tidak ditemukan."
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

print("Jumlah data awal:", jumlah_awal)
print("Jumlah data valid:", jumlah_valid)
print("Data tidak digunakan:", jumlah_awal - jumlah_valid)

if jumlah_valid <= K_MAX:
    raise ValueError(
        "Jumlah data tidak mencukupi untuk pengujian K."
    )

latitude = df["latitude"].to_numpy(dtype=float)
longitude = df["longitude"].to_numpy(dtype=float)

print("\nStatistik koordinat:")
print(
    df[["latitude", "longitude"]].describe().round(5)
)


# ============================================================
# 3. TRANSFORMASI KOORDINAT GEOGRAFIS CARTESIAN 3D
# ============================================================

print("\n[2] TRANSFORMASI KOORDINAT GEOGRAFIS")

lat_rad = np.radians(latitude)
lon_rad = np.radians(longitude)

# Transformasi ke koordinat Cartesian 3D
X_geo = np.column_stack([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad)
])

print("Transformasi berhasil.")
print("Jumlah fitur:", X_geo.shape[1])
print("Fitur: X, Y, Z")


# ============================================================
# 4. MATRIKS JARAK CHORD DAN HAVERSINE
# ============================================================

print("\n[3] MENGHITUNG MATRIKS JARAK")

# Jarak Euclidean 3D pada koordinat Cartesian
distance_chord = pairwise_distances(
    X_geo,
    metric="euclidean"
)

# Haversine memerlukan urutan latitude, longitude
# dalam satuan radian.
X_rad = np.column_stack([
    lat_rad,
    lon_rad
])

distance_haversine = pairwise_distances(
    X_rad,
    metric="haversine"
)

# Konversi jarak sudut Haversine menjadi kilometer
distance_haversine_km = (
    distance_haversine * EARTH_RADIUS_KM
)

print("Matriks jarak Chord berhasil dibuat.")
print("Matriks jarak Haversine berhasil dibuat.")
print("Satuan Haversine:", "kilometer")


# ============================================================
# 5. PENGUJIAN ELBOW, SILHOUETTE, DAN DBI
# ============================================================

print("\n[4] PENGUJIAN MODEL K-MEANS")

k_values = list(range(K_MIN, K_MAX + 1))

hasil_evaluasi = []
hasil_distribusi = []

model_labels = {}

for k in k_values:

    print("\n" + "-" * 60)
    print(f"MENGUJI K = {k}")
    print("-" * 60)

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    labels = model.fit_predict(X_geo)

    model_labels[k] = labels

    # --------------------------------------------------------
    # A. ELBOW METHOD
    # --------------------------------------------------------

    inertia = model.inertia_

    # --------------------------------------------------------
    # B. SILHOUETTE CHORD 3D
    # --------------------------------------------------------

    silhouette_chord = silhouette_score(
        distance_chord,
        labels,
        metric="precomputed"
    )

    # --------------------------------------------------------
    # C. SILHOUETTE HAVERSINE
    # --------------------------------------------------------

    silhouette_haversine = silhouette_score(
        distance_haversine,
        labels,
        metric="precomputed"
    )

    # --------------------------------------------------------
    # D. DAVIES-BOULDIN INDEX
    # --------------------------------------------------------

    dbi = davies_bouldin_score(
        X_geo,
        labels
    )

    # --------------------------------------------------------
    # E. DISTRIBUSI ANGGOTA CLUSTER
    # --------------------------------------------------------

    ukuran_cluster = np.bincount(
        labels,
        minlength=k
    )

    jumlah_terkecil = int(ukuran_cluster.min())
    jumlah_terbesar = int(ukuran_cluster.max())

    rata_rata = float(ukuran_cluster.mean())

    hasil_evaluasi.append({
        "k": k,
        "inertia": inertia,
        "silhouette_chord": silhouette_chord,
        "silhouette_haversine": silhouette_haversine,
        "davies_bouldin": dbi,
        "cluster_terkecil": jumlah_terkecil,
        "cluster_terbesar": jumlah_terbesar,
        "rata_rata_anggota": rata_rata
    })

    for cluster_id, jumlah in enumerate(ukuran_cluster):

        hasil_distribusi.append({
            "k": k,
            "cluster": cluster_id,
            "jumlah_destinasi": int(jumlah),
            "persentase": (
                jumlah / jumlah_valid * 100
            )
        })

    print(f"Inertia                 : {inertia:.6f}")
    print(f"Silhouette Chord 3D     : {silhouette_chord:.6f}")
    print(f"Silhouette Haversine    : {silhouette_haversine:.6f}")
    print(f"Davies-Bouldin Index    : {dbi:.6f}")
    print(f"Cluster terkecil        : {jumlah_terkecil}")
    print(f"Cluster terbesar        : {jumlah_terbesar}")


# ============================================================
# 6. MENYIMPAN TABEL EVALUASI
# ============================================================

print("\n[5] MENYIMPAN HASIL EVALUASI")

df_evaluasi = pd.DataFrame(hasil_evaluasi)

df_evaluasi.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "evaluasi_kmeans_geografis_lengkap.csv"
    ),
    index=False
)

df_distribusi = pd.DataFrame(hasil_distribusi)

df_distribusi.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "distribusi_cluster_kmeans_geografis.csv"
    ),
    index=False
)

print("Tabel evaluasi berhasil disimpan.")


# ============================================================
# 7. GRAFIK ELBOW METHOD
# ============================================================

print("\n[6] MEMBUAT GRAFIK ELBOW")

plt.figure(figsize=(10, 6))

plt.plot(
    df_evaluasi["k"],
    df_evaluasi["inertia"],
    marker="o"
)

plt.title("Elbow Method K-Means Geografis")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.xticks(k_values)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "elbow_kmeans_geografis.png"
    ),
    dpi=300
)

plt.close()

print("Grafik Elbow berhasil disimpan.")


# ============================================================
# 8. GRAFIK SILHOUETTE SCORE
# ============================================================

print("\n[7] MEMBUAT GRAFIK SILHOUETTE")

plt.figure(figsize=(10, 6))

plt.plot(
    df_evaluasi["k"],
    df_evaluasi["silhouette_chord"],
    marker="o",
    label="Silhouette Chord 3D"
)

plt.plot(
    df_evaluasi["k"],
    df_evaluasi["silhouette_haversine"],
    marker="s",
    linestyle="--",
    label="Silhouette Haversine"
)

plt.title("Silhouette Score K-Means Geografis")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Silhouette Score")
plt.xticks(k_values)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "silhouette_kmeans_geografis.png"
    ),
    dpi=300
)

plt.close()

print("Grafik Silhouette berhasil disimpan.")


# ============================================================
# 9. GRAFIK DAVIES-BOULDIN INDEX
# ============================================================

print("\n[8] MEMBUAT GRAFIK DBI")

plt.figure(figsize=(10, 6))

plt.plot(
    df_evaluasi["k"],
    df_evaluasi["davies_bouldin"],
    marker="o"
)

plt.title("Davies-Bouldin Index K-Means Geografis")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Davies-Bouldin Index")
plt.xticks(k_values)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "dbi_kmeans_geografis.png"
    ),
    dpi=300
)

plt.close()

print("Grafik DBI berhasil disimpan.")


# ============================================================
# 10. KANDIDAT BERDASARKAN METRIK
# ============================================================

print("\n[9] KANDIDAT BERDASARKAN METRIK")

best_silhouette = df_evaluasi.loc[
    df_evaluasi[
        "silhouette_haversine"
    ].idxmax()
]

best_chord = df_evaluasi.loc[
    df_evaluasi[
        "silhouette_chord"
    ].idxmax()
]

best_dbi = df_evaluasi.loc[
    df_evaluasi[
        "davies_bouldin"
    ].idxmin()
]

print(
    "Silhouette Haversine tertinggi: "
    f"K={int(best_silhouette['k'])}, "
    f"nilai={best_silhouette['silhouette_haversine']:.6f}"
)

print(
    "Silhouette Chord tertinggi: "
    f"K={int(best_chord['k'])}, "
    f"nilai={best_chord['silhouette_chord']:.6f}"
)

print(
    "DBI terendah: "
    f"K={int(best_dbi['k'])}, "
    f"nilai={best_dbi['davies_bouldin']:.6f}"
)


# ============================================================
# 11. ANALISIS KANDIDAT K = 7 DAN K = 11
# ============================================================

print("\n[10] ANALISIS KANDIDAT K = 7 DAN K = 11")

K_KANDIDAT = [7, 11]

ANALISIS_DIR = os.path.join(
    OUTPUT_DIR,
    "analisis_kandidat"
)

os.makedirs(ANALISIS_DIR, exist_ok=True)


def koordinat_pusat_cluster(X, labels, cluster_id):
    """
    Menghitung pusat geografis cluster menggunakan
    rata-rata koordinat Cartesian 3D.
    """

    anggota = X[labels == cluster_id]

    pusat = anggota.mean(axis=0)

    latitude_pusat = np.degrees(
        np.arctan2(
            pusat[2],
            np.sqrt(pusat[0]**2 + pusat[1]**2)
        )
    )

    longitude_pusat = np.degrees(
        np.arctan2(pusat[1], pusat[0])
    )

    return latitude_pusat, longitude_pusat


for k in K_KANDIDAT:

    print("\n" + "=" * 65)
    print(f"ANALISIS PROFIL CLUSTER K = {k}")
    print("=" * 65)

    # Menggunakan label dari eksperimen sebelumnya
    labels = model_labels[k]

    df_hasil = df.copy()
    df_hasil["cluster"] = labels

    # Menangani nilai kosong untuk analisis kategori
    df_hasil["provinsi_analisis"] = (
        df_hasil["provinsi"]
        .fillna("Tidak diketahui")
    )

    df_hasil["kategori_analisis"] = (
        df_hasil["kategori"]
        .fillna("Tidak diketahui")
    )

    profil_cluster = []
    distribusi_provinsi = []
    distribusi_kategori = []

    # --------------------------------------------------------
    # A. PROFIL SETIAP CLUSTER
    # --------------------------------------------------------

    for cluster_id in range(k):

        data_cluster = df_hasil[
            df_hasil["cluster"] == cluster_id
        ]

        jumlah = len(data_cluster)

        provinsi_dominan = (
            data_cluster["provinsi_analisis"]
            .value_counts()
        )

        kategori_dominan = (
            data_cluster["kategori_analisis"]
            .value_counts()
        )

        pusat_lat, pusat_lon = koordinat_pusat_cluster(
            X_geo,
            labels,
            cluster_id
        )

        profil_cluster.append({
            "cluster": cluster_id,
            "jumlah_destinasi": jumlah,
            "persentase": jumlah / jumlah_valid * 100,
            "provinsi_dominan": provinsi_dominan.index[0],
            "jumlah_provinsi_dominan": int(
                provinsi_dominan.iloc[0]
            ),
            "kategori_dominan": kategori_dominan.index[0],
            "jumlah_kategori_dominan": int(
                kategori_dominan.iloc[0]
            ),
            "latitude_pusat": pusat_lat,
            "longitude_pusat": pusat_lon
        })

        # ----------------------------------------------------
        # B. DISTRIBUSI PROVINSI
        # ----------------------------------------------------

        for provinsi, jumlah_provinsi in (
            provinsi_dominan.items()
        ):

            distribusi_provinsi.append({
                "cluster": cluster_id,
                "provinsi": provinsi,
                "jumlah_destinasi": int(jumlah_provinsi)
            })

        # ----------------------------------------------------
        # C. DISTRIBUSI KATEGORI
        # ----------------------------------------------------

        for kategori, jumlah_kategori in (
            kategori_dominan.items()
        ):

            distribusi_kategori.append({
                "cluster": cluster_id,
                "kategori": kategori,
                "jumlah_destinasi": int(jumlah_kategori)
            })

    df_profil = pd.DataFrame(profil_cluster)

    df_provinsi = pd.DataFrame(distribusi_provinsi)

    df_kategori = pd.DataFrame(distribusi_kategori)

    # --------------------------------------------------------
    # D. MENYIMPAN HASIL CSV
    # --------------------------------------------------------

    df_profil.to_csv(
        os.path.join(
            ANALISIS_DIR,
            f"profil_cluster_k{k}.csv"
        ),
        index=False
    )

    df_provinsi.to_csv(
        os.path.join(
            ANALISIS_DIR,
            f"distribusi_provinsi_k{k}.csv"
        ),
        index=False
    )

    df_kategori.to_csv(
        os.path.join(
            ANALISIS_DIR,
            f"distribusi_kategori_k{k}.csv"
        ),
        index=False
    )

    df_hasil.drop(
        columns=[
            "provinsi_analisis",
            "kategori_analisis"
        ]
    ).to_csv(
        os.path.join(
            ANALISIS_DIR,
            f"destinasi_cluster_k{k}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # E. VISUALISASI PERSEBARAN GEOGRAFIS
    # --------------------------------------------------------

    plt.figure(figsize=(13, 8))

    scatter = plt.scatter(
        longitude,
        latitude,
        c=labels,
        cmap="tab20",
        s=25,
        alpha=0.75
    )

    # Menampilkan pusat geografis setiap cluster
    for _, row in df_profil.iterrows():

        plt.scatter(
            row["longitude_pusat"],
            row["latitude_pusat"],
            marker="X",
            s=180,
            edgecolors="black",
            linewidths=1.2,
            color="white",
            zorder=5
        )

        plt.annotate(
            f"C{int(row['cluster'])}",
            (
                row["longitude_pusat"],
                row["latitude_pusat"]
            ),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold"
        )

    plt.colorbar(
        scatter,
        label="Label Cluster"
    )

    plt.title(
        f"Persebaran Geografis K-Means (K={k})"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            ANALISIS_DIR,
            f"peta_persebaran_k{k}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # F. MENAMPILKAN RINGKASAN
    # --------------------------------------------------------

    print("\nProfil cluster:")

    print(
        df_profil.round(4).to_string(
            index=False
        )
    )

    print(
        f"\nJumlah destinasi teranalisis: "
        f"{df_profil['jumlah_destinasi'].sum()}"
    )

    print(f"Visualisasi K={k} berhasil dibuat.")

print("\nAnalisis kandidat K=7 dan K=11 selesai.")
print("Lokasi hasil:", ANALISIS_DIR)


# ============================================================
# 11. RINGKASAN AKHIR
# ============================================================

print("\n" + "=" * 75)
print("RINGKASAN PENGUJIAN K-MEANS GEOGRAFIS")
print("=" * 75)

print(
    df_evaluasi.round(6).to_string(
        index=False
    )
)

print("\nJumlah destinasi:", jumlah_valid)
print(f"Rentang K: {K_MIN} sampai {K_MAX}")
print("Jumlah percobaan:", len(k_values))

print("\nSeluruh hasil tersimpan di:")
print(OUTPUT_DIR)

print("\nK FINAL TELAH DITETAPKAN: K = 11.")
print("Model K-Means geografis final berhasil disimpan.")

print("\n" + "=" * 75)
print("PENGUJIAN K-MEANS GEOGRAFIS SELESAI")
print("=" * 75)


# ============================================================
# 12. FINALISASI MODEL K-MEANS GEOGRAFIS K = 11
# ============================================================

print("\n[11] FINALISASI MODEL K-MEANS GEOGRAFIS")

K_FINAL = 11

FINAL_DIR = os.path.join(
    OUTPUT_DIR,
    "model_final"
)

os.makedirs(FINAL_DIR, exist_ok=True)

# ------------------------------------------------------------
# A. MELATIH MODEL FINAL
# ------------------------------------------------------------

model_final = KMeans(
    n_clusters=K_FINAL,
    random_state=RANDOM_STATE,
    n_init=N_INIT
)

labels_final = model_final.fit_predict(X_geo)

print("Model K-Means final berhasil dilatih.")
print("Jumlah cluster:", K_FINAL)

# ------------------------------------------------------------
# B. MENYIMPAN MODEL
# ------------------------------------------------------------

joblib.dump(
    model_final,
    os.path.join(
        FINAL_DIR,
        "kmeans_geografis_final.pkl"
    )
)

# ------------------------------------------------------------
# C. MENYIMPAN LABEL CLUSTER DESTINASI
# ------------------------------------------------------------

df_final = df.copy()

df_final["cluster"] = labels_final

df_final.to_csv(
    os.path.join(
        FINAL_DIR,
        "hasil_kmeans_k11.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# D. MENYIMPAN KOORDINAT PUSAT CLUSTER
# ------------------------------------------------------------

data_centroid = []

for cluster_id, pusat in enumerate(
    model_final.cluster_centers_
):

    latitude_pusat = np.degrees(
        np.arctan2(
            pusat[2],
            np.sqrt(pusat[0]**2 + pusat[1]**2)
        )
    )

    longitude_pusat = np.degrees(
        np.arctan2(pusat[1], pusat[0])
    )

    data_centroid.append({
        "cluster": cluster_id,
        "latitude_pusat": latitude_pusat,
        "longitude_pusat": longitude_pusat
    })

df_centroid = pd.DataFrame(data_centroid)

df_centroid.to_csv(
    os.path.join(
        FINAL_DIR,
        "centroid_k11.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# E. MENYIMPAN PROFIL CLUSTER FINAL
# ------------------------------------------------------------

profil_final = []

for cluster_id in range(K_FINAL):

    data_cluster = df_final[
        df_final["cluster"] == cluster_id
    ]

    provinsi_dominan = (
        data_cluster["provinsi"]
        .fillna("Tidak diketahui")
        .value_counts()
    )

    kategori_dominan = (
        data_cluster["kategori"]
        .fillna("Tidak diketahui")
        .value_counts()
    )

    jumlah = len(data_cluster)

    profil_final.append({
        "cluster": cluster_id,
        "jumlah_destinasi": jumlah,
        "persentase": jumlah / jumlah_valid * 100,
        "provinsi_dominan": provinsi_dominan.index[0],
        "jumlah_provinsi_dominan": int(
            provinsi_dominan.iloc[0]
        ),
        "kategori_dominan": kategori_dominan.index[0],
        "jumlah_kategori_dominan": int(
            kategori_dominan.iloc[0]
        )
    })

df_profil_final = pd.DataFrame(profil_final)

df_profil_final.to_csv(
    os.path.join(
        FINAL_DIR,
        "profil_cluster_k11.csv"
    ),
    index=False
)

# ------------------------------------------------------------
# F. VALIDASI HASIL MODEL FINAL
# ------------------------------------------------------------

jumlah_anggota = np.bincount(
    labels_final,
    minlength=K_FINAL
)

print("\nValidasi model final:")
print("Jumlah data:", len(df_final))
print("Jumlah cluster:", len(jumlah_anggota))
print("Jumlah anggota seluruh cluster:", jumlah_anggota.sum())
print("Cluster terkecil:", jumlah_anggota.min())
print("Cluster terbesar:", jumlah_anggota.max())

print("\nProfil cluster final:")
print(
    df_profil_final.round(4).to_string(
        index=False
    )
)

print("\nSeluruh berkas model final tersimpan di:")
print(FINAL_DIR)

print("\nK-MEANS GEOGRAFIS FINAL: K = 11")