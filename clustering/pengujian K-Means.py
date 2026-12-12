
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FILE_INPUT = os.path.join(
    BASE_DIR,
    "data",
    "wisata_indonesia_scope_final.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "hasil",
    "kmeans_eksperimen"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

K_MIN = 2
K_MAX = 15

RANDOM_STATE = 42
N_INIT = 20

print("=" * 70)
print("PENGUJIAN ALGORITMA K-MEANS - NUSA MERIDIAN")
print("=" * 70)


# ============================================================
# 2. MEMUAT DAN MEMERIKSA DATASET
# ============================================================

print("\n[1] MEMUAT DATASET")

if not os.path.exists(FILE_INPUT):
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {FILE_INPUT}"
    )

df = pd.read_csv(FILE_INPUT)

print("Ukuran dataset awal:", df.shape)

# Memastikan kolom koordinat tersedia
kolom_fitur = ["latitude", "longitude"]

for kolom in kolom_fitur:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan."
        )

# Mengubah koordinat menjadi numerik
for kolom in kolom_fitur:
    df[kolom] = pd.to_numeric(
        df[kolom],
        errors="coerce"
    )

jumlah_awal = len(df)

# Menghapus koordinat kosong
df = df.dropna(
    subset=kolom_fitur
).copy()

# Memeriksa validitas koordinat
mask_valid = (
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
)

df = df.loc[mask_valid].reset_index(drop=True)

print("Jumlah data awal:", jumlah_awal)
print("Jumlah data valid:", len(df))
print("Data tidak digunakan:", jumlah_awal - len(df))

if len(df) < K_MAX:
    raise ValueError(
        "Jumlah data tidak mencukupi untuk pengujian K."
    )

# Memilih fitur spasial
X = df[kolom_fitur].to_numpy(dtype=float)

# Konversi koordinat menjadi radian
X_rad = np.radians(X)

print("\nFitur yang digunakan:")
print(kolom_fitur)

print("\nStatistik koordinat:")
print(df[kolom_fitur].describe())


# ============================================================
# 3. MENYIAPKAN MATRIKS JARAK HAVERSINE
# ============================================================

print("\n[2] MENGHITUNG JARAK HAVERSINE")

distance_matrix = pairwise_distances(
    X_rad,
    metric="haversine"
)

print("Matriks jarak berhasil dibuat.")


# ============================================================
# 4. PENGUJIAN ELBOW METHOD
# ============================================================

print("\n[3] PENGUJIAN ELBOW METHOD")

k_values = range(K_MIN, K_MAX + 1)

inertia_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    model.fit(X)

    inertia_values.append(
        model.inertia_
    )

    print(
        f"K = {k:2d} | "
        f"Inertia = {model.inertia_:.4f}"
    )

# Menyimpan hasil Elbow
df_elbow = pd.DataFrame({
    "k": list(k_values),
    "inertia": inertia_values
})

df_elbow.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hasil_elbow_kmeans.csv"
    ),
    index=False
)

# Membuat grafik Elbow
plt.figure(figsize=(10, 6))

plt.plot(
    df_elbow["k"],
    df_elbow["inertia"],
    marker="o"
)

plt.title("Elbow Method K-Means")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "elbow_kmeans.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 5. PENGUJIAN SILHOUETTE SCORE
# ============================================================

print("\n[4] PENGUJIAN SILHOUETTE SCORE")

hasil_silhouette = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    labels = model.fit_predict(X)

    # Silhouette berdasarkan jarak Haversine
    sil_haversine = silhouette_score(
        distance_matrix,
        labels,
        metric="precomputed"
    )

    # Silhouette berdasarkan jarak Euclidean
    sil_euclidean = silhouette_score(
        X,
        labels,
        metric="euclidean"
    )

    hasil_silhouette.append({
        "k": k,
        "silhouette_haversine": sil_haversine,
        "silhouette_euclidean": sil_euclidean
    })

    print(
        f"K = {k:2d} | "
        f"Silhouette Haversine = {sil_haversine:.4f} | "
        f"Silhouette Euclidean = {sil_euclidean:.4f}"
    )

df_silhouette = pd.DataFrame(
    hasil_silhouette
)

df_silhouette.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hasil_silhouette_kmeans.csv"
    ),
    index=False
)

# Grafik Silhouette
plt.figure(figsize=(10, 6))

plt.plot(
    df_silhouette["k"],
    df_silhouette["silhouette_haversine"],
    marker="o",
    label="Silhouette Haversine"
)

plt.plot(
    df_silhouette["k"],
    df_silhouette["silhouette_euclidean"],
    marker="s",
    linestyle="--",
    label="Silhouette Euclidean"
)

plt.title("Silhouette Score K-Means")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "silhouette_kmeans.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 6. PENGUJIAN DAVIES-BOULDIN INDEX
# ============================================================

print("\n[5] PENGUJIAN DAVIES-BOULDIN INDEX")

hasil_dbi = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    labels = model.fit_predict(X)

    dbi = davies_bouldin_score(
        X,
        labels
    )

    hasil_dbi.append({
        "k": k,
        "davies_bouldin": dbi
    })

    print(
        f"K = {k:2d} | "
        f"DBI = {dbi:.4f}"
    )

df_dbi = pd.DataFrame(
    hasil_dbi
)

df_dbi.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "hasil_dbi_kmeans.csv"
    ),
    index=False
)

# Grafik DBI
plt.figure(figsize=(10, 6))

plt.plot(
    df_dbi["k"],
    df_dbi["davies_bouldin"],
    marker="o"
)

plt.title("Davies-Bouldin Index K-Means")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Davies-Bouldin Index")
plt.xticks(list(k_values))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "dbi_kmeans.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 7. MENGGABUNGKAN HASIL EVALUASI
# ============================================================

print("\n[6] RINGKASAN HASIL PENGUJIAN")

hasil_evaluasi = (
    df_elbow
    .merge(df_silhouette, on="k")
    .merge(df_dbi, on="k")
)

hasil_evaluasi.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "evaluasi_kmeans_lengkap.csv"
    ),
    index=False
)

print(
    hasil_evaluasi.round(4).to_string(
        index=False
    )
)


# ============================================================
# 8. KANDIDAT BERDASARKAN METRIK
# ============================================================

best_silhouette = hasil_evaluasi.loc[
    hasil_evaluasi[
        "silhouette_haversine"
    ].idxmax()
]

best_dbi = hasil_evaluasi.loc[
    hasil_evaluasi[
        "davies_bouldin"
    ].idxmin()
]

print("\nKANDIDAT BERDASARKAN METRIK")

print(
    "Silhouette Haversine tertinggi:",
    f"K = {int(best_silhouette['k'])}",
    f"| Nilai = {best_silhouette['silhouette_haversine']:.4f}"
)

print(
    "DBI terendah:",
    f"K = {int(best_dbi['k'])}",
    f"| Nilai = {best_dbi['davies_bouldin']:.4f}"
)


# ============================================================
# 9. RINGKASAN AKHIR
# ============================================================

print("\n" + "=" * 70)
print("PENGUJIAN K-MEANS SELESAI")
print("=" * 70)

print("Jumlah data:", len(df))
print(f"Rentang K yang diuji: {K_MIN} sampai {K_MAX}")
print("Jumlah percobaan:", len(list(k_values)))

print("\nFile hasil disimpan di:")
print(OUTPUT_DIR)

print("\nK final BELUM ditentukan.")
print("Penentuan K final dilakukan setelah analisis seluruh hasil.")



# ============================================================
# 10. EKSPERIMEN K-MEANS KEDUA (K=2 SAMPAI K=20)
# ============================================================

print("\n" + "=" * 70)
print("EKSPERIMEN K-MEANS KEDUA (K=2 SAMPAI K=20)")
print("=" * 70)

K_MIN_2 = 2
K_MAX_2 = 20

OUTPUT_DIR_2 = os.path.join(
    BASE_DIR,
    "hasil",
    "kmeans_eksperimen_k2_k20"
)

os.makedirs(OUTPUT_DIR_2, exist_ok=True)

k_values_2 = range(K_MIN_2, K_MAX_2 + 1)

hasil_eksperimen_2 = []

for k in k_values_2:

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    labels = model.fit_predict(X)

    silhouette_haversine = silhouette_score(
        distance_matrix,
        labels,
        metric="precomputed"
    )

    silhouette_euclidean = silhouette_score(
        X,
        labels
    )

    dbi = davies_bouldin_score(
        X,
        labels
    )

    jumlah_anggota = np.bincount(
        labels,
        minlength=k
    )

    hasil_eksperimen_2.append({
        "k": k,
        "inertia": model.inertia_,
        "silhouette_haversine": silhouette_haversine,
        "silhouette_euclidean": silhouette_euclidean,
        "davies_bouldin": dbi,
        "ukuran_cluster_terkecil": jumlah_anggota.min(),
        "ukuran_cluster_terbesar": jumlah_anggota.max()
    })

    print(
        f"K={k:2d} | "
        f"Inertia={model.inertia_:.4f} | "
        f"Silhouette={silhouette_haversine:.4f} | "
        f"DBI={dbi:.4f}"
    )

# Membuat tabel hasil eksperimen kedua
df_eksperimen_2 = pd.DataFrame(
    hasil_eksperimen_2
)

df_eksperimen_2.to_csv(
    os.path.join(
        OUTPUT_DIR_2,
        "evaluasi_kmeans_k2_k20.csv"
    ),
    index=False
)

print("\nRINGKASAN EKSPERIMEN KEDUA")
print(
    df_eksperimen_2.round(4).to_string(
        index=False
    )
)

# ============================================================
# 11. GRAFIK ELBOW EKSPERIMEN KEDUA
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    df_eksperimen_2["k"],
    df_eksperimen_2["inertia"],
    marker="o"
)

plt.title("Elbow Method K-Means (K=2 sampai K=20)")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values_2))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR_2,
        "elbow_kmeans_k2_k20.png"
    ),
    dpi=300
)

plt.show()

# ============================================================
# 12. GRAFIK SILHOUETTE EKSPERIMEN KEDUA
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    df_eksperimen_2["k"],
    df_eksperimen_2["silhouette_haversine"],
    marker="o",
    label="Silhouette Haversine"
)

plt.plot(
    df_eksperimen_2["k"],
    df_eksperimen_2["silhouette_euclidean"],
    marker="s",
    linestyle="--",
    label="Silhouette Euclidean"
)

plt.title("Silhouette Score K-Means (K=2 sampai K=20)")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values_2))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR_2,
        "silhouette_kmeans_k2_k20.png"
    ),
    dpi=300
)

plt.show()

# ============================================================
# 13. GRAFIK DBI EKSPERIMEN KEDUA
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    df_eksperimen_2["k"],
    df_eksperimen_2["davies_bouldin"],
    marker="o"
)

plt.title("Davies-Bouldin Index K-Means (K=2 sampai K=20)")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("Davies-Bouldin Index")
plt.xticks(list(k_values_2))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR_2,
        "dbi_kmeans_k2_k20.png"
    ),
    dpi=300
)

plt.show()

# ============================================================
# 14. KANDIDAT METRIK EKSPERIMEN KEDUA
# ============================================================

best_sil_2 = df_eksperimen_2.loc[
    df_eksperimen_2[
        "silhouette_haversine"
    ].idxmax()
]

best_dbi_2 = df_eksperimen_2.loc[
    df_eksperimen_2[
        "davies_bouldin"
    ].idxmin()
]

print("\nKANDIDAT BERDASARKAN METRIK EKSPERIMEN KEDUA")

print(
    f"Silhouette tertinggi: K={int(best_sil_2['k'])}, "
    f"nilai={best_sil_2['silhouette_haversine']:.4f}"
)

print(
    f"DBI terendah: K={int(best_dbi_2['k'])}, "
    f"nilai={best_dbi_2['davies_bouldin']:.4f}"
)

print("\nEksperimen K-Means kedua selesai.")
print("Hasil tersimpan di:", OUTPUT_DIR_2)



# ============================================================
# 15. ANALISIS KARAKTERISTIK CLUSTER K-MEANS
# ============================================================

print("\n" + "=" * 75)
print("EKSPERIMEN K-MEANS KETIGA")
print("ANALISIS KARAKTERISTIK CLUSTER")
print("=" * 75)

# Kandidat jumlah cluster
K_KANDIDAT = [7, 11, 16, 19]

OUTPUT_DIR_3 = os.path.join(
    BASE_DIR,
    "hasil",
    "kmeans_analisis_karakteristik"
)

os.makedirs(OUTPUT_DIR_3, exist_ok=True)

# Memastikan kolom pendukung tersedia
kolom_pendukung = [
    "nama_wisata",
    "kategori",
    "provinsi",
    "kota_kabupaten"
]

for kolom in kolom_pendukung:
    if kolom not in df.columns:
        raise ValueError(
            f"Kolom {kolom} tidak ditemukan."
        )

ringkasan_semua = []

# ============================================================
# 16. PEMODELAN ULANG SETIAP KANDIDAT
# ============================================================

for k in K_KANDIDAT:

    print("\n" + "=" * 75)
    print(f"ANALISIS K-MEANS DENGAN K = {k}")
    print("=" * 75)

    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT
    )

    labels = model.fit_predict(X)

    data_hasil = df.copy()

    kolom_cluster = f"cluster_k{k}"
    data_hasil[kolom_cluster] = labels

    # --------------------------------------------------------
    # A. DISTRIBUSI ANGGOTA CLUSTER
    # --------------------------------------------------------

    distribusi = (
        data_hasil[kolom_cluster]
        .value_counts()
        .sort_index()
    )

    print("\nDISTRIBUSI DESTINASI SETIAP CLUSTER")

    for cluster, jumlah in distribusi.items():

        print(
            f"Cluster {cluster}: {jumlah} destinasi "
            f"({jumlah / len(data_hasil) * 100:.2f}%)"
        )

        ringkasan_semua.append({
            "k": k,
            "cluster": cluster,
            "jumlah_destinasi": jumlah,
            "persentase": jumlah / len(data_hasil) * 100
        })

    # --------------------------------------------------------
    # B. PROFIL GEOGRAFIS DAN KATEGORI
    # --------------------------------------------------------

    profil = (
        data_hasil
        .groupby(kolom_cluster)
        .agg(
            jumlah_destinasi=("nama_wisata", "count"),
            rata_latitude=("latitude", "mean"),
            rata_longitude=("longitude", "mean"),
            provinsi_terbanyak=(
                "provinsi",
                lambda x: (
                    x.mode().iloc[0]
                    if not x.mode().empty else "-"
                )
            ),
            kategori_dominan=(
                "kategori",
                lambda x: (
                    x.mode().iloc[0]
                    if not x.mode().empty else "-"
                )
            )
        )
        .reset_index()
        .rename(columns={kolom_cluster: "cluster"})
    )

    print("\nPROFIL SETIAP CLUSTER")
    print(profil.round(5).to_string(index=False))

    # Simpan profil
    profil.to_csv(
        os.path.join(
            OUTPUT_DIR_3,
            f"profil_cluster_k{k}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # C. PROVINSI TERBANYAK SETIAP CLUSTER
    # --------------------------------------------------------

    profil_provinsi = (
        data_hasil
        .groupby([kolom_cluster, "provinsi"])
        .size()
        .reset_index(name="jumlah_destinasi")
        .sort_values(
            [kolom_cluster, "jumlah_destinasi"],
            ascending=[True, False]
        )
    )

    profil_provinsi.to_csv(
        os.path.join(
            OUTPUT_DIR_3,
            f"distribusi_provinsi_k{k}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # D. DISTRIBUSI KATEGORI SETIAP CLUSTER
    # --------------------------------------------------------

    profil_kategori = (
        data_hasil
        .groupby([kolom_cluster, "kategori"])
        .size()
        .reset_index(name="jumlah_destinasi")
        .sort_values(
            [kolom_cluster, "jumlah_destinasi"],
            ascending=[True, False]
        )
    )

    profil_kategori.to_csv(
        os.path.join(
            OUTPUT_DIR_3,
            f"distribusi_kategori_k{k}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # E. DAFTAR DESTINASI SETIAP CLUSTER
    # --------------------------------------------------------

    kolom_daftar = [
        "nama_wisata",
        "kategori",
        "provinsi",
        "kota_kabupaten",
        "latitude",
        "longitude",
        kolom_cluster
    ]

    data_hasil[kolom_daftar].to_csv(
        os.path.join(
            OUTPUT_DIR_3,
            f"daftar_destinasi_k{k}.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # F. VISUALISASI GEOGRAFIS
    # --------------------------------------------------------

    plt.figure(figsize=(12, 7))

    scatter = plt.scatter(
        data_hasil["longitude"],
        data_hasil["latitude"],
        c=labels,
        cmap="tab20",
        s=22,
        alpha=0.75
    )

    plt.scatter(
        model.cluster_centers_[:, 1],
        model.cluster_centers_[:, 0],
        marker="X",
        s=160,
        c="red",
        edgecolors="black",
        label="Centroid"
    )

    plt.title(
        f"Persebaran Cluster K-Means (K={k})"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.colorbar(
        scatter,
        label="Cluster"
    )
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR_3,
            f"visualisasi_kmeans_k{k}.png"
        ),
        dpi=300
    )

    plt.close()

    print(
        f"\nSeluruh analisis K={k} berhasil disimpan."
    )


# ============================================================
# 17. RINGKASAN DISTRIBUSI SEMUA KANDIDAT
# ============================================================

df_ringkasan = pd.DataFrame(
    ringkasan_semua
)

df_ringkasan.to_csv(
    os.path.join(
        OUTPUT_DIR_3,
        "ringkasan_distribusi_semua_k.csv"
    ),
    index=False
)

print("\n" + "=" * 75)
print("RINGKASAN DISTRIBUSI SELURUH KANDIDAT")
print("=" * 75)

print(
    df_ringkasan.to_string(index=False)
)

print("\n" + "=" * 75)
print("ANALISIS KARAKTERISTIK CLUSTER SELESAI")
print("=" * 75)

print("Hasil disimpan di:")
print(OUTPUT_DIR_3)
