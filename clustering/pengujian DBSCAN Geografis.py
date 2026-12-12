
# ============================================================
# PENGUJIAN DBSCAN GEOGRAFIS - TAHAP 1
# Persiapan Data dan Analisis K-Distance
# NUSA MERIDIAN
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neighbors import NearestNeighbors


# ============================================================
# 1. KONFIGURASI PATH
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "wisata_indonesia_scope_final.csv"

OUTPUT_DIR = ROOT_DIR / "hasil" / "dbscan_geografis" / "eksperimen"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0088

MIN_SAMPLES_LIST = [4, 5, 6, 8, 10]


# ============================================================
# 2. MEMUAT DATASET
# ============================================================

print("=" * 65)
print("PENGUJIAN DBSCAN GEOGRAFIS - TAHAP 1")
print("=" * 65)

df = pd.read_csv(DATA_PATH)

print("\nDataset berhasil dimuat.")
print(f"Jumlah data awal : {len(df)}")
print(f"Jumlah kolom     : {len(df.columns)}")

# Memastikan koordinat tersedia
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

df = df.dropna(subset=["latitude", "longitude"]).copy()

print(f"Jumlah data valid: {len(df)}")

# Validasi rentang koordinat
valid_coordinates = (
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
)

if not valid_coordinates.all():
    raise ValueError("Ditemukan koordinat di luar rentang yang valid.")

print("Validasi koordinat berhasil.")


# ============================================================
# 3. KONVERSI KOORDINAT KE RADIAN
# ============================================================

coordinates_rad = np.radians(
    df[["latitude", "longitude"]].to_numpy()
)

print("\nKoordinat berhasil dikonversi ke radian.")


# ============================================================
# 4. ANALISIS K-DISTANCE
# ============================================================

k_distance_results = {}

print("\nMemulai analisis k-distance...")

for min_samples in MIN_SAMPLES_LIST:

    print(f"Menghitung k-distance untuk min_samples={min_samples}")

    neighbors = NearestNeighbors(
        n_neighbors=min_samples,
        metric="haversine",
        algorithm="ball_tree"
    )

    neighbors.fit(coordinates_rad)

    distances, indices = neighbors.kneighbors(coordinates_rad)

    # Jarak ke tetangga ke-min_samples
    # Kolom terakhir mencakup titik itu sendiri dalam hitungan
    distances_km = distances[:, -1] * EARTH_RADIUS_KM

    # Urutkan jarak dari terkecil ke terbesar
    sorted_distances = np.sort(distances_km)

    k_distance_results[min_samples] = sorted_distances


# ============================================================
# 5. MENYIMPAN HASIL K-DISTANCE KE CSV
# ============================================================

k_distance_df = pd.DataFrame(k_distance_results)

csv_path = OUTPUT_DIR / "hasil_k_distance.csv"

k_distance_df.to_csv(csv_path, index=False)

print(f"\nHasil k-distance disimpan: {csv_path}")


# ============================================================
# 6. VISUALISASI GRAFIK K-DISTANCE
# ============================================================

plt.figure(figsize=(12, 7))

for min_samples, distances in k_distance_results.items():

    plt.plot(
        range(1, len(distances) + 1),
        distances,
        label=f"min_samples = {min_samples}"
    )

plt.title(
    "Grafik K-Distance DBSCAN Geografis",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Jumlah Titik Data (Terurut)")
plt.ylabel("Jarak ke Tetangga Terdekat ke-k (km)")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

graph_path = OUTPUT_DIR / "grafik_k_distance.png"

plt.savefig(graph_path, dpi=300, bbox_inches="tight")
plt.show()

print(f"Grafik k-distance disimpan: {graph_path}")


# ============================================================
# 7. RINGKASAN
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN ANALISIS K-DISTANCE")
print("=" * 65)

print(f"Jumlah data dianalisis : {len(df)}")
print(f"Metode jarak           : Haversine")
print(f"Satuan jarak           : Kilometer")
print(f"Min_samples diuji      : {MIN_SAMPLES_LIST}")

for min_samples, distances in k_distance_results.items():

    print(
        f"min_samples={min_samples:2d} | "
        f"Minimum={distances.min():.4f} km | "
        f"Median={np.median(distances):.4f} km | "
        f"Maksimum={distances.max():.4f} km"
    )

print("\nFile eksperimen tersimpan di:")
print(OUTPUT_DIR)

print("\nTAHAP 1 DBSCAN SELESAI.")



# ============================================================
# TAHAP 2 - PENGUJIAN KOMBINASI PARAMETER DBSCAN GEOGRAFIS
# NUSA MERIDIAN
# ============================================================

from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics import pairwise_distances


# ============================================================
# 1. KONFIGURASI PARAMETER
# ============================================================

EPS_VALUES_KM = [25, 50, 75, 100, 125, 150, 175, 200, 250, 300]

MIN_SAMPLES_VALUES = [4, 5, 6, 8, 10]

print("\n" + "=" * 65)
print("TAHAP 2 - PENGUJIAN KOMBINASI PARAMETER DBSCAN")
print("=" * 65)

print(f"Jumlah kandidat eps         : {len(EPS_VALUES_KM)}")
print(f"Jumlah kandidat min_samples : {len(MIN_SAMPLES_VALUES)}")
print(f"Total kombinasi             : "
      f"{len(EPS_VALUES_KM) * len(MIN_SAMPLES_VALUES)}")


# ============================================================
# 2. MENYIAPKAN KOORDINAT GEOGRAFIS
# ============================================================

# Konversi koordinat geografis ke Cartesian 3D unit sphere.
# Digunakan untuk perhitungan Davies-Bouldin Index.

lat_rad = coordinates_rad[:, 0]
lon_rad = coordinates_rad[:, 1]

X_geo = np.column_stack([
    np.cos(lat_rad) * np.cos(lon_rad),
    np.cos(lat_rad) * np.sin(lon_rad),
    np.sin(lat_rad)
])

# Matriks jarak Haversine dalam radian.
# Dihitung sekali agar tidak perlu menghitung ulang
# untuk setiap kombinasi parameter.

distance_matrix = pairwise_distances(
    coordinates_rad,
    metric="haversine"
)


# ============================================================
# 3. PENGUJIAN 50 KOMBINASI PARAMETER
# ============================================================

results = []

total_combinations = (
    len(EPS_VALUES_KM) * len(MIN_SAMPLES_VALUES)
)

combination_number = 0

for min_samples in MIN_SAMPLES_VALUES:

    for eps_km in EPS_VALUES_KM:

        combination_number += 1

        print(
            f"\nPengujian {combination_number}/{total_combinations} | "
            f"eps={eps_km} km | min_samples={min_samples}"
        )

        # Konversi kilometer ke radian
        eps_rad = eps_km / EARTH_RADIUS_KM

        # Membentuk model DBSCAN
        model = DBSCAN(
            eps=eps_rad,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree"
        )

        labels = model.fit_predict(coordinates_rad)

        # Menghitung jumlah cluster tanpa noise
        unique_labels = set(labels)

        n_clusters = len(unique_labels - {-1})

        # Mengidentifikasi noise
        noise_mask = labels == -1

        n_noise = int(noise_mask.sum())

        noise_percentage = (
            n_noise / len(labels)
        ) * 100

        # Menghitung ukuran cluster
        cluster_sizes = [
            int(np.sum(labels == cluster_id))
            for cluster_id in unique_labels
            if cluster_id != -1
        ]

        if cluster_sizes:
            min_cluster_size = min(cluster_sizes)
            max_cluster_size = max(cluster_sizes)
        else:
            min_cluster_size = 0
            max_cluster_size = 0

        # Nilai evaluasi awal
        silhouette = np.nan
        dbi = np.nan

        # Evaluasi hanya pada data non-noise
        non_noise_mask = ~noise_mask

        labels_non_noise = labels[non_noise_mask]

        n_non_noise_clusters = len(
            np.unique(labels_non_noise)
        )

        if (
            n_non_noise_clusters >= 2
            and n_non_noise_clusters < len(labels_non_noise)
        ):

            # Silhouette menggunakan jarak Haversine
            distance_non_noise = distance_matrix[
                np.ix_(non_noise_mask, non_noise_mask)
            ]

            silhouette = silhouette_score(
                distance_non_noise,
                labels_non_noise,
                metric="precomputed"
            )

            # DBI menggunakan representasi koordinat 3D
            dbi = davies_bouldin_score(
                X_geo[non_noise_mask],
                labels_non_noise
            )

        # Menyimpan hasil pengujian
        results.append({
            "eps_km": eps_km,
            "min_samples": min_samples,
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_percentage": noise_percentage,
            "min_cluster_size": min_cluster_size,
            "max_cluster_size": max_cluster_size,
            "silhouette_haversine": silhouette,
            "davies_bouldin_index": dbi
        })

        print(
            f"Cluster={n_clusters} | "
            f"Noise={n_noise} ({noise_percentage:.2f}%) | "
            f"Silhouette={silhouette:.4f}"
            if not np.isnan(silhouette)
            else
            f"Cluster={n_clusters} | "
            f"Noise={n_noise} ({noise_percentage:.2f}%) | "
            f"Silhouette tidak dapat dihitung"
        )


# ============================================================
# 4. MENYIMPAN TABEL HASIL PENGUJIAN
# ============================================================

results_df = pd.DataFrame(results)

results_path = (
    OUTPUT_DIR / "hasil_pengujian_parameter.csv"
)

results_df.to_csv(results_path, index=False)

print("\nTabel hasil pengujian berhasil disimpan.")


# ============================================================
# 5. MENAMPILKAN HASIL PENGUJIAN
# ============================================================

print("\n" + "=" * 65)
print("TABEL HASIL PENGUJIAN DBSCAN")
print("=" * 65)

print(
    results_df.round(4).to_string(index=False)
)


# ============================================================
# 6. VISUALISASI SILHOUETTE DAN NOISE
# ============================================================

silhouette_pivot = results_df.pivot(
    index="min_samples",
    columns="eps_km",
    values="silhouette_haversine"
)

noise_pivot = results_df.pivot(
    index="min_samples",
    columns="eps_km",
    values="noise_percentage"
)

fig, axes = plt.subplots(2, 1, figsize=(14, 11))

# Grafik Silhouette
im1 = axes[0].imshow(
    silhouette_pivot.to_numpy(),
    aspect="auto",
    interpolation="nearest"
)

axes[0].set_title(
    "Silhouette Score - DBSCAN Geografis"
)

axes[0].set_xlabel("eps (km)")
axes[0].set_ylabel("min_samples")

axes[0].set_xticks(
    range(len(silhouette_pivot.columns))
)

axes[0].set_xticklabels(
    silhouette_pivot.columns
)

axes[0].set_yticks(
    range(len(silhouette_pivot.index))
)

axes[0].set_yticklabels(
    silhouette_pivot.index
)

fig.colorbar(im1, ax=axes[0], label="Silhouette Score")


# Grafik persentase noise
im2 = axes[1].imshow(
    noise_pivot.to_numpy(),
    aspect="auto",
    interpolation="nearest",
    vmin=0,
    vmax=100
)

axes[1].set_title(
    "Persentase Noise - DBSCAN Geografis"
)

axes[1].set_xlabel("eps (km)")
axes[1].set_ylabel("min_samples")

axes[1].set_xticks(
    range(len(noise_pivot.columns))
)

axes[1].set_xticklabels(
    noise_pivot.columns
)

axes[1].set_yticks(
    range(len(noise_pivot.index))
)

axes[1].set_yticklabels(
    noise_pivot.index
)

fig.colorbar(im2, ax=axes[1], label="Noise (%)")

plt.tight_layout()

evaluation_graph_path = (
    OUTPUT_DIR / "grafik_evaluasi_dbscan.png"
)

plt.savefig(
    evaluation_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 7. RINGKASAN HASIL EKSPERIMEN
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN EKSPERIMEN DBSCAN")
print("=" * 65)

valid_results = results_df.dropna(
    subset=[
        "silhouette_haversine",
        "davies_bouldin_index"
    ]
)

print(
    f"Jumlah kombinasi diuji : {len(results_df)}"
)

print(
    f"Kombinasi dengan evaluasi valid : "
    f"{len(valid_results)}"
)

if not valid_results.empty:

    best_silhouette = valid_results.loc[
        valid_results["silhouette_haversine"].idxmax()
    ]

    best_dbi = valid_results.loc[
        valid_results["davies_bouldin_index"].idxmin()
    ]

    print("\nKombinasi dengan Silhouette tertinggi:")
    print(best_silhouette.to_string())

    print("\nKombinasi dengan DBI terendah:")
    print(best_dbi.to_string())

print("\nFile hasil pengujian:")
print(results_path)

print("\nGrafik evaluasi:")
print(evaluation_graph_path)

print("\nTAHAP 2 DBSCAN SELESAI.")



# ============================================================
# TAHAP 3 - PENYEMPURNAAN PARAMETER DBSCAN GEOGRAFIS
# NUSA MERIDIAN
# ============================================================

print("\n" + "=" * 65)
print("TAHAP 3 - PENYEMPURNAAN PARAMETER DBSCAN")
print("=" * 65)


# ============================================================
# 1. KONFIGURASI PARAMETER LANJUTAN
# ============================================================

EPS_REFINED_KM = [40, 50, 60, 70, 80, 90, 100]

MIN_SAMPLES_REFINED = [4, 5, 6, 8]

total_refined = (
    len(EPS_REFINED_KM) * len(MIN_SAMPLES_REFINED)
)

print(f"Jumlah kandidat eps         : {len(EPS_REFINED_KM)}")
print(f"Jumlah kandidat min_samples : {len(MIN_SAMPLES_REFINED)}")
print(f"Total kombinasi             : {total_refined}")


# ============================================================
# 2. PENGUJIAN KOMBINASI PARAMETER
# ============================================================

refined_results = []

combination_number = 0

for min_samples in MIN_SAMPLES_REFINED:

    for eps_km in EPS_REFINED_KM:

        combination_number += 1

        print(
            f"\nPengujian {combination_number}/{total_refined} | "
            f"eps={eps_km} km | min_samples={min_samples}"
        )

        eps_rad = eps_km / EARTH_RADIUS_KM

        model = DBSCAN(
            eps=eps_rad,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree"
        )

        labels = model.fit_predict(coordinates_rad)

        unique_labels = set(labels)

        n_clusters = len(unique_labels - {-1})

        noise_mask = labels == -1

        n_noise = int(noise_mask.sum())

        noise_percentage = (
            n_noise / len(labels)
        ) * 100

        cluster_sizes = [
            int(np.sum(labels == cluster_id))
            for cluster_id in unique_labels
            if cluster_id != -1
        ]

        if cluster_sizes:
            min_cluster_size = min(cluster_sizes)
            max_cluster_size = max(cluster_sizes)
        else:
            min_cluster_size = 0
            max_cluster_size = 0

        silhouette = np.nan
        dbi = np.nan

        non_noise_mask = ~noise_mask

        labels_non_noise = labels[non_noise_mask]

        n_non_noise_clusters = len(
            np.unique(labels_non_noise)
        )

        if (
            n_non_noise_clusters >= 2
            and n_non_noise_clusters < len(labels_non_noise)
        ):

            distance_non_noise = distance_matrix[
                np.ix_(non_noise_mask, non_noise_mask)
            ]

            silhouette = silhouette_score(
                distance_non_noise,
                labels_non_noise,
                metric="precomputed"
            )

            dbi = davies_bouldin_score(
                X_geo[non_noise_mask],
                labels_non_noise
            )

        refined_results.append({
            "eps_km": eps_km,
            "min_samples": min_samples,
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_percentage": noise_percentage,
            "min_cluster_size": min_cluster_size,
            "max_cluster_size": max_cluster_size,
            "silhouette_haversine": silhouette,
            "davies_bouldin_index": dbi
        })

        print(
            f"Cluster={n_clusters} | "
            f"Noise={n_noise} ({noise_percentage:.2f}%) | "
            f"Silhouette={silhouette:.4f}"
            if not np.isnan(silhouette)
            else
            f"Cluster={n_clusters} | "
            f"Noise={n_noise} ({noise_percentage:.2f}%) | "
            f"Silhouette tidak dapat dihitung"
        )


# ============================================================
# 3. MENYIMPAN HASIL PENGUJIAN
# ============================================================

refined_df = pd.DataFrame(refined_results)

refined_path = (
    OUTPUT_DIR / "hasil_penyempurnaan_parameter.csv"
)

refined_df.to_csv(refined_path, index=False)

print("\nHasil penyempurnaan parameter berhasil disimpan.")


# ============================================================
# 4. MENAMPILKAN TABEL HASIL
# ============================================================

print("\n" + "=" * 65)
print("HASIL PENYEMPURNAAN PARAMETER DBSCAN")
print("=" * 65)

print(
    refined_df.round(4).to_string(index=False)
)


# ============================================================
# 5. VISUALISASI EVALUASI
# ============================================================

silhouette_refined = refined_df.pivot(
    index="min_samples",
    columns="eps_km",
    values="silhouette_haversine"
)

noise_refined = refined_df.pivot(
    index="min_samples",
    columns="eps_km",
    values="noise_percentage"
)

fig, axes = plt.subplots(2, 1, figsize=(13, 10))

# Heatmap Silhouette
im1 = axes[0].imshow(
    silhouette_refined.to_numpy(),
    aspect="auto",
    interpolation="nearest"
)

axes[0].set_title(
    "Silhouette Score - Penyempurnaan DBSCAN"
)

axes[0].set_xlabel("eps (km)")
axes[0].set_ylabel("min_samples")

axes[0].set_xticks(range(len(EPS_REFINED_KM)))
axes[0].set_xticklabels(EPS_REFINED_KM)

axes[0].set_yticks(range(len(MIN_SAMPLES_REFINED)))
axes[0].set_yticklabels(MIN_SAMPLES_REFINED)

fig.colorbar(
    im1,
    ax=axes[0],
    label="Silhouette Score"
)


# Heatmap Noise
im2 = axes[1].imshow(
    noise_refined.to_numpy(),
    aspect="auto",
    interpolation="nearest",
    vmin=0,
    vmax=100
)

axes[1].set_title(
    "Persentase Noise - Penyempurnaan DBSCAN"
)

axes[1].set_xlabel("eps (km)")
axes[1].set_ylabel("min_samples")

axes[1].set_xticks(range(len(EPS_REFINED_KM)))
axes[1].set_xticklabels(EPS_REFINED_KM)

axes[1].set_yticks(range(len(MIN_SAMPLES_REFINED)))
axes[1].set_yticklabels(MIN_SAMPLES_REFINED)

fig.colorbar(
    im2,
    ax=axes[1],
    label="Noise (%)"
)

plt.tight_layout()

refined_graph_path = (
    OUTPUT_DIR / "grafik_penyempurnaan_dbscan.png"
)

plt.savefig(
    refined_graph_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 6. RINGKASAN HASIL PENYEMPURNAAN
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN TAHAP 3 DBSCAN")
print("=" * 65)

valid_refined = refined_df.dropna(
    subset=[
        "silhouette_haversine",
        "davies_bouldin_index"
    ]
)

print(f"Jumlah kombinasi diuji : {len(refined_df)}")
print(f"Kombinasi evaluasi valid : {len(valid_refined)}")

if not valid_refined.empty:

    best_silhouette = valid_refined.loc[
        valid_refined["silhouette_haversine"].idxmax()
    ]

    best_dbi = valid_refined.loc[
        valid_refined["davies_bouldin_index"].idxmin()
    ]

    print("\nSilhouette tertinggi:")
    print(best_silhouette.to_string())

    print("\nDBI terendah:")
    print(best_dbi.to_string())

print("\nFile hasil:")
print(refined_path)

print("\nGrafik evaluasi:")
print(refined_graph_path)

print("\nTAHAP 3 DBSCAN SELESAI.")



# ============================================================
# TAHAP 4 - ANALISIS PROFIL DAN PERSEBARAN CLUSTER DBSCAN
# NUSA MERIDIAN
# ============================================================

print("\n" + "=" * 65)
print("TAHAP 4 - ANALISIS PROFIL CLUSTER DBSCAN")
print("=" * 65)


# ============================================================
# 1. KONFIGURASI KANDIDAT
# ============================================================

CANDIDATES = {
    "kandidat_A": {
        "eps_km": 50,
        "min_samples": 6
    },
    "kandidat_B": {
        "eps_km": 70,
        "min_samples": 5
    },
    "kandidat_C": {
        "eps_km": 80,
        "min_samples": 8
    }
}

PROFILE_DIR = (
    ROOT_DIR / "hasil" / "dbscan_geografis" / "analisis_cluster"
)

PROFILE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FUNGSI ANALISIS PROFIL CLUSTER
# ============================================================

def get_dominant_value(series):

    values = series.dropna().astype(str)

    if values.empty:
        return "Tidak diketahui"

    return values.value_counts().index[0]


def analyze_candidate(candidate_name, params):

    eps_km = params["eps_km"]
    min_samples = params["min_samples"]

    print("\n" + "=" * 65)
    print(f"ANALISIS {candidate_name.upper()}")
    print(f"eps = {eps_km} km | min_samples = {min_samples}")
    print("=" * 65)

    # --------------------------------------------------------
    # Membentuk model DBSCAN
    # --------------------------------------------------------

    model = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree"
    )

    labels = model.fit_predict(coordinates_rad)

    result_df = df.copy()
    result_df["cluster"] = labels

    # --------------------------------------------------------
    # Ringkasan cluster dan noise
    # --------------------------------------------------------

    n_clusters = len(set(labels) - {-1})
    noise_count = int(np.sum(labels == -1))
    noise_percentage = noise_count / len(labels) * 100

    print(f"Jumlah destinasi : {len(result_df)}")
    print(f"Jumlah cluster   : {n_clusters}")
    print(f"Jumlah noise     : {noise_count}")
    print(f"Persentase noise : {noise_percentage:.2f}%")

    # --------------------------------------------------------
    # Membuat profil setiap cluster
    # --------------------------------------------------------

    profile_rows = []

    for cluster_id in sorted(set(labels)):

        if cluster_id == -1:
            continue

        cluster_data = result_df[
            result_df["cluster"] == cluster_id
        ]

        profile_rows.append({
            "cluster": cluster_id,
            "jumlah_destinasi": len(cluster_data),
            "persentase_dataset": (
                len(cluster_data) / len(result_df) * 100
            ),
            "provinsi_dominan": get_dominant_value(
                cluster_data["provinsi"]
            ),
            "kategori_dominan": get_dominant_value(
                cluster_data["kategori"]
            ),
            "kota_kabupaten_unik": (
                cluster_data["kota_kabupaten"]
                .nunique()
            )
        })

    profile_df = pd.DataFrame(profile_rows)

    # --------------------------------------------------------
    # Folder khusus kandidat
    # --------------------------------------------------------

    candidate_dir = PROFILE_DIR / candidate_name
    candidate_dir.mkdir(parents=True, exist_ok=True)

    # Simpan seluruh destinasi beserta label
    destination_path = (
        candidate_dir / "hasil_destinasi_cluster.csv"
    )

    result_df.to_csv(destination_path, index=False)

    # Simpan profil cluster
    profile_path = (
        candidate_dir / "profil_cluster.csv"
    )

    profile_df.to_csv(profile_path, index=False)

    # Simpan data noise secara terpisah
    noise_df = result_df[
        result_df["cluster"] == -1
    ].copy()

    noise_path = candidate_dir / "data_noise.csv"

    noise_df.to_csv(noise_path, index=False)

    # --------------------------------------------------------
    # Ringkasan distribusi kategori dan provinsi
    # --------------------------------------------------------

    distribution_rows = []

    for cluster_id in sorted(set(labels) - {-1}):

        cluster_data = result_df[
            result_df["cluster"] == cluster_id
        ]

        for category, count in (
            cluster_data["kategori"]
            .value_counts()
            .items()
        ):

            distribution_rows.append({
                "cluster": cluster_id,
                "jenis": "kategori",
                "nama": category,
                "jumlah": count
            })

        for province, count in (
            cluster_data["provinsi"]
            .value_counts()
            .items()
        ):

            distribution_rows.append({
                "cluster": cluster_id,
                "jenis": "provinsi",
                "nama": province,
                "jumlah": count
            })

    distribution_df = pd.DataFrame(distribution_rows)

    distribution_path = (
        candidate_dir / "distribusi_provinsi_kategori.csv"
    )

    distribution_df.to_csv(
        distribution_path,
        index=False
    )

    # --------------------------------------------------------
    # Visualisasi persebaran geografis
    # --------------------------------------------------------

    plt.figure(figsize=(14, 8))

    cluster_ids = sorted(set(labels) - {-1})

    cmap = plt.get_cmap(
        "tab20",
        max(len(cluster_ids), 1)
    )

    for i, cluster_id in enumerate(cluster_ids):

        cluster_data = result_df[
            result_df["cluster"] == cluster_id
        ]

        plt.scatter(
            cluster_data["longitude"],
            cluster_data["latitude"],
            s=28,
            alpha=0.75,
            color=cmap(i),
            label=f"Cluster {cluster_id}"
        )

    # Noise ditampilkan dengan tanda silang
    if noise_count > 0:

        plt.scatter(
            noise_df["longitude"],
            noise_df["latitude"],
            s=35,
            marker="x",
            color="black",
            alpha=0.7,
            label="Noise"
        )

    plt.title(
        f"Persebaran Cluster DBSCAN - {candidate_name}\n"
        f"eps={eps_km} km, min_samples={min_samples}"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.grid(alpha=0.25)
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8
    )

    plt.tight_layout()

    map_path = candidate_dir / "persebaran_cluster.png"

    plt.savefig(
        map_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # --------------------------------------------------------
    # Menampilkan profil cluster
    # --------------------------------------------------------

    print("\nPROFIL SETIAP CLUSTER")

    if not profile_df.empty:
        print(
            profile_df.round(2).to_string(index=False)
        )

    print("\nFile hasil disimpan di:")
    print(candidate_dir)

    return {
        "candidate": candidate_name,
        "eps_km": eps_km,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise": noise_count,
        "noise_percentage": noise_percentage,
        "profile": profile_df,
        "result": result_df
    }


# ============================================================
# 3. ANALISIS SELURUH KANDIDAT
# ============================================================

candidate_results = []

for candidate_name, params in CANDIDATES.items():

    candidate_result = analyze_candidate(
        candidate_name,
        params
    )

    candidate_results.append(candidate_result)


# ============================================================
# 4. RINGKASAN PERBANDINGAN KANDIDAT
# ============================================================

comparison_df = pd.DataFrame([
    {
        "kandidat": result["candidate"],
        "eps_km": result["eps_km"],
        "min_samples": result["min_samples"],
        "jumlah_cluster": result["n_clusters"],
        "jumlah_noise": result["n_noise"],
        "persentase_noise": result["noise_percentage"]
    }
    for result in candidate_results
])

comparison_path = (
    PROFILE_DIR / "perbandingan_kandidat.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 65)
print("PERBANDINGAN KANDIDAT DBSCAN")
print("=" * 65)

print(comparison_df.round(2).to_string(index=False))

print("\nTAHAP 4 DBSCAN SELESAI.")



# ============================================================
# TAHAP 5 - PEMERIKSAAN KOMPOSISI CLUSTER DBSCAN
# NUSA MERIDIAN
# ============================================================

print("\n" + "=" * 65)
print("TAHAP 5 - PEMERIKSAAN KOMPOSISI CLUSTER DBSCAN")
print("=" * 65)


# ============================================================
# 1. FUNGSI MEMBUAT TABEL KOMPOSISI
# ============================================================

def create_composition_table(data, column_name):

    temp = data.copy()

    # Menangani nilai kosong agar tetap terlihat dalam analisis
    temp[column_name] = (
        temp[column_name]
        .fillna("Tidak diketahui")
        .astype(str)
    )

    composition = (
        temp.groupby(
            ["cluster", column_name],
            dropna=False
        )
        .size()
        .reset_index(name="jumlah_destinasi")
    )

    # Menghitung total anggota setiap cluster
    composition["total_cluster"] = (
        composition.groupby("cluster")[
            "jumlah_destinasi"
        ].transform("sum")
    )

    # Persentase terhadap anggota cluster masing-masing
    composition["persentase_cluster"] = (
        composition["jumlah_destinasi"]
        / composition["total_cluster"]
        * 100
    )

    composition = composition.sort_values(
        ["cluster", "jumlah_destinasi"],
        ascending=[True, False]
    )

    return composition


# ============================================================
# 2. FUNGSI ANALISIS JANGKAUAN GEOGRAFIS
# ============================================================

def create_geographic_range(data):

    rows = []

    clustered_data = data[data["cluster"] != -1]

    for cluster_id, group in clustered_data.groupby("cluster"):

        rows.append({
            "cluster": cluster_id,
            "jumlah_destinasi": len(group),

            "jumlah_provinsi": (
                group["provinsi"].nunique()
            ),

            "jumlah_kota_kabupaten": (
                group["kota_kabupaten"].nunique()
            ),

            "latitude_min": group["latitude"].min(),
            "latitude_max": group["latitude"].max(),

            "longitude_min": group["longitude"].min(),
            "longitude_max": group["longitude"].max(),

            "latitude_rentang": (
                group["latitude"].max()
                - group["latitude"].min()
            ),

            "longitude_rentang": (
                group["longitude"].max()
                - group["longitude"].min()
            )
        })

    return pd.DataFrame(rows)


# ============================================================
# 3. FUNGSI ANALISIS NOISE
# ============================================================

def create_noise_summary(data):

    noise_data = data[data["cluster"] == -1].copy()

    rows = []

    for column_name in ["provinsi", "kategori"]:

        temp = noise_data.copy()

        temp[column_name] = (
            temp[column_name]
            .fillna("Tidak diketahui")
            .astype(str)
        )

        counts = temp[column_name].value_counts()

        for value, count in counts.items():

            rows.append({
                "jenis": column_name,
                "nama": value,
                "jumlah_noise": int(count),
                "persentase_noise": (
                    count / len(noise_data) * 100
                    if len(noise_data) > 0
                    else 0
                ),
                "persentase_seluruh_dataset": (
                    count / len(data) * 100
                )
            })

    return pd.DataFrame(rows)


# ============================================================
# 4. ANALISIS KOMPOSISI SETIAP KANDIDAT
# ============================================================

for candidate_result in candidate_results:

    candidate_name = candidate_result["candidate"]

    result_df = candidate_result["result"].copy()

    candidate_dir = (
        PROFILE_DIR / candidate_name
    )

    print("\n" + "=" * 65)
    print(f"PEMERIKSAAN {candidate_name.upper()}")
    print("=" * 65)

    # --------------------------------------------------------
    # A. Komposisi provinsi
    # --------------------------------------------------------

    province_composition = create_composition_table(
        result_df[result_df["cluster"] != -1],
        "provinsi"
    )

    province_path = (
        candidate_dir / "komposisi_provinsi.csv"
    )

    province_composition.to_csv(
        province_path,
        index=False
    )

    # --------------------------------------------------------
    # B. Komposisi kategori
    # --------------------------------------------------------

    category_composition = create_composition_table(
        result_df[result_df["cluster"] != -1],
        "kategori"
    )

    category_path = (
        candidate_dir / "komposisi_kategori.csv"
    )

    category_composition.to_csv(
        category_path,
        index=False
    )

    # --------------------------------------------------------
    # C. Jangkauan geografis
    # --------------------------------------------------------

    geographic_range = create_geographic_range(
        result_df
    )

    geographic_path = (
        candidate_dir / "jangkauan_geografis.csv"
    )

    geographic_range.to_csv(
        geographic_path,
        index=False
    )

    # --------------------------------------------------------
    # D. Komposisi noise
    # --------------------------------------------------------

    noise_summary = create_noise_summary(
        result_df
    )

    noise_path = (
        candidate_dir / "ringkasan_noise.csv"
    )

    noise_summary.to_csv(
        noise_path,
        index=False
    )

    # --------------------------------------------------------
    # E. Ringkasan hasil di terminal
    # --------------------------------------------------------

    print("\nKOMPOSISI PROVINSI TERATAS")

    print(
        province_composition.groupby("cluster")
        .head(3)
        .round(2)
        .to_string(index=False)
    )

    print("\nKOMPOSISI KATEGORI TERATAS")

    print(
        category_composition.groupby("cluster")
        .head(3)
        .round(2)
        .to_string(index=False)
    )

    print("\nJANGKAUAN GEOGRAFIS")

    print(
        geographic_range.round(4).to_string(index=False)
    )

    print("\nRINGKASAN NOISE")

    if not noise_summary.empty:
        print(
            noise_summary.round(2).to_string(index=False)
        )
    else:
        print("Tidak terdapat data noise.")

    print("\nFile analisis disimpan di:")
    print(candidate_dir)


# ============================================================
# 5. RINGKASAN AKHIR TAHAP 5
# ============================================================

print("\n" + "=" * 65)
print("TAHAP 5 DBSCAN SELESAI")
print("=" * 65)

print("Pemeriksaan komposisi selesai untuk:")
for candidate_name in CANDIDATES:
    print(f"- {candidate_name}")

print("\nSeluruh file disimpan di:")
print(PROFILE_DIR)



# ============================================================
# TAHAP 6 - PENGUKURAN JARAK GEOGRAFIS ANTARANGGOTA CLUSTER
# NUSA MERIDIAN
# ============================================================

from sklearn.metrics import pairwise_distances


print("\n" + "=" * 65)
print("TAHAP 6 - PENGUKURAN JARAK GEOGRAFIS CLUSTER DBSCAN")
print("=" * 65)


# ============================================================
# 1. KONFIGURASI KANDIDAT
# ============================================================

DISTANCE_CANDIDATES = {
    "kandidat_A": {
        "eps_km": 50,
        "min_samples": 6
    },
    "kandidat_C": {
        "eps_km": 80,
        "min_samples": 8
    }
}

DISTANCE_DIR = (
    ROOT_DIR / "hasil" / "dbscan_geografis" / "analisis_jarak"
)

DISTANCE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. FUNGSI MENGHITUNG JARAK ANTARANGGOTA CLUSTER
# ============================================================

def calculate_cluster_distances(data):

    cluster_rows = []
    all_pair_distances = []

    clustered_data = data[data["cluster"] != -1]

    for cluster_id, group in clustered_data.groupby("cluster"):

        # Koordinat latitude dan longitude dalam radian
        coords_rad = np.radians(
            group[["latitude", "longitude"]].to_numpy()
        )

        # Matriks jarak Haversine
        distance_matrix_cluster = pairwise_distances(
            coords_rad,
            metric="haversine"
        ) * EARTH_RADIUS_KM

        # Mengambil jarak setiap pasangan titik satu kali
        upper_indices = np.triu_indices(
            len(group),
            k=1
        )

        pair_distances = distance_matrix_cluster[
            upper_indices
        ]

        if len(pair_distances) == 0:
            continue

        all_pair_distances.extend(
            pair_distances.tolist()
        )

        cluster_rows.append({
            "cluster": cluster_id,
            "jumlah_destinasi": len(group),
            "jumlah_pasangan": len(pair_distances),
            "jarak_rata_rata_km": np.mean(pair_distances),
            "jarak_median_km": np.median(pair_distances),
            "jarak_persentil_95_km": np.percentile(
                pair_distances, 95
            ),
            "jarak_maksimum_km": np.max(pair_distances)
        })

    cluster_distance_df = pd.DataFrame(cluster_rows)

    return cluster_distance_df, np.array(all_pair_distances)


# ============================================================
# 3. ANALISIS KANDIDAT A DAN C
# ============================================================

candidate_distance_summaries = []

for candidate_name, params in DISTANCE_CANDIDATES.items():

    print("\n" + "=" * 65)
    print(f"ANALISIS JARAK {candidate_name.upper()}")
    print("=" * 65)

    eps_km = params["eps_km"]
    min_samples = params["min_samples"]

    # Membentuk ulang model dengan parameter kandidat
    model = DBSCAN(
        eps=eps_km / EARTH_RADIUS_KM,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree"
    )

    labels = model.fit_predict(coordinates_rad)

    result_df = df.copy()
    result_df["cluster"] = labels

    # Menghitung jarak setiap cluster
    cluster_distance_df, all_pair_distances = (
        calculate_cluster_distances(result_df)
    )

    # Folder hasil khusus kandidat
    candidate_dir = DISTANCE_DIR / candidate_name
    candidate_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # A. Menyimpan hasil jarak setiap cluster
    # --------------------------------------------------------

    cluster_distance_path = (
        candidate_dir / "jarak_antaranggota_cluster.csv"
    )

    cluster_distance_df.to_csv(
        cluster_distance_path,
        index=False
    )

    # --------------------------------------------------------
    # B. Menghitung ringkasan kandidat
    # --------------------------------------------------------

    n_clusters = len(cluster_distance_df)

    n_noise = int(np.sum(labels == -1))

    if len(all_pair_distances) > 0:

        pooled_mean = np.mean(all_pair_distances)
        pooled_median = np.median(all_pair_distances)
        pooled_p95 = np.percentile(all_pair_distances, 95)
        pooled_max = np.max(all_pair_distances)

    else:

        pooled_mean = np.nan
        pooled_median = np.nan
        pooled_p95 = np.nan
        pooled_max = np.nan

    summary = {
        "kandidat": candidate_name,
        "eps_km": eps_km,
        "min_samples": min_samples,
        "jumlah_cluster": n_clusters,
        "jumlah_noise": n_noise,

        "rata_rata_jarak_cluster_km": (
            cluster_distance_df["jarak_rata_rata_km"].mean()
        ),

        "median_jarak_cluster_km": (
            cluster_distance_df["jarak_median_km"].median()
        ),

        "rata_rata_persentil_95_cluster_km": (
            cluster_distance_df["jarak_persentil_95_km"].mean()
        ),

        "rata_rata_maksimum_cluster_km": (
            cluster_distance_df["jarak_maksimum_km"].mean()
        ),

        "rata_rata_seluruh_pasangan_km": pooled_mean,
        "median_seluruh_pasangan_km": pooled_median,
        "persentil_95_seluruh_pasangan_km": pooled_p95,
        "maksimum_seluruh_pasangan_km": pooled_max
    }

    candidate_distance_summaries.append(summary)

    # --------------------------------------------------------
    # C. Menampilkan hasil
    # --------------------------------------------------------

    print(f"eps                 : {eps_km} km")
    print(f"min_samples         : {min_samples}")
    print(f"Jumlah cluster      : {n_clusters}")
    print(f"Jumlah noise        : {n_noise}")

    print("\nJARAK SETIAP CLUSTER")

    print(
        cluster_distance_df.round(2).to_string(index=False)
    )

    print("\nRINGKASAN JARAK SELURUH PASANGAN")

    print(f"Rata-rata : {pooled_mean:.2f} km")
    print(f"Median    : {pooled_median:.2f} km")
    print(f"P95       : {pooled_p95:.2f} km")
    print(f"Maksimum  : {pooled_max:.2f} km")

    print("\nHasil disimpan di:")
    print(candidate_dir)


# ============================================================
# 4. MENYIMPAN PERBANDINGAN KANDIDAT
# ============================================================

distance_comparison_df = pd.DataFrame(
    candidate_distance_summaries
)

comparison_path = (
    DISTANCE_DIR / "ringkasan_jangkauan_kandidat.csv"
)

distance_comparison_df.to_csv(
    comparison_path,
    index=False
)


# ============================================================
# 5. RINGKASAN AKHIR
# ============================================================

print("\n" + "=" * 65)
print("PERBANDINGAN JANGKAUAN GEOGRAFIS KANDIDAT")
print("=" * 65)

print(
    distance_comparison_df.round(2).to_string(index=False)
)

print("\nFile perbandingan disimpan di:")
print(comparison_path)

print("\nTAHAP 6 DBSCAN SELESAI.")



# ============================================================
# TAHAP 7 - FINALISASI MODEL DBSCAN GEOGRAFIS
# Kandidat A: eps = 50 km, min_samples = 6
# ============================================================

import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)
from sklearn.metrics.pairwise import haversine_distances


print("\n" + "=" * 65)
print("TAHAP 7 - FINALISASI MODEL DBSCAN GEOGRAFIS")
print("=" * 65)

# ------------------------------------------------------------
# 1. KONFIGURASI MODEL FINAL
# ------------------------------------------------------------

DATA_PATH = "data/wisata_indonesia_scope_final.csv"

OUTPUT_DIR = "hasil/dbscan_geografis/model_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPS_KM = 50
MIN_SAMPLES = 6
EARTH_RADIUS_KM = 6371.0088

EPS_RAD = EPS_KM / EARTH_RADIUS_KM

# ------------------------------------------------------------
# 2. MEMUAT DAN MEMVALIDASI DATA
# ------------------------------------------------------------

df_final = pd.read_csv(DATA_PATH)

jumlah_awal = len(df_final)

df_final["latitude"] = pd.to_numeric(
    df_final["latitude"], errors="coerce"
)
df_final["longitude"] = pd.to_numeric(
    df_final["longitude"], errors="coerce"
)

df_final = df_final.dropna(
    subset=["latitude", "longitude"]
).copy()

if len(df_final) != 565:
    raise ValueError(
        f"Jumlah data tidak sesuai. Ditemukan {len(df_final)} "
        "baris, seharusnya 565 destinasi."
    )

print(f"Jumlah data awal       : {jumlah_awal}")
print(f"Jumlah koordinat valid : {len(df_final)}")

# ------------------------------------------------------------
# 3. KONVERSI KOORDINAT KE RADIAN
# ------------------------------------------------------------

coordinates_rad = np.radians(
    df_final[["latitude", "longitude"]].values
)

# ------------------------------------------------------------
# 4. PELATIHAN MODEL DBSCAN FINAL
# ------------------------------------------------------------

model_final = DBSCAN(
    eps=EPS_RAD,
    min_samples=MIN_SAMPLES,
    metric="haversine",
    algorithm="ball_tree"
)

model_final.fit(coordinates_rad)

labels = model_final.labels_
df_final["cluster"] = labels

jumlah_noise = int(np.sum(labels == -1))
jumlah_tercluster = int(np.sum(labels != -1))

cluster_labels = sorted(
    label for label in set(labels) if label != -1
)

jumlah_cluster = len(cluster_labels)

print("\nHASIL CLUSTERING FINAL")
print(f"Jumlah cluster          : {jumlah_cluster}")
print(f"Destinasi dalam cluster : {jumlah_tercluster}")
print(f"Destinasi noise         : {jumlah_noise}")

# ------------------------------------------------------------
# 5. VALIDASI HASIL TERHADAP KANDIDAT A
# ------------------------------------------------------------

if jumlah_cluster != 14:
    raise ValueError(
        f"Jumlah cluster tidak sesuai kandidat A: {jumlah_cluster}"
    )

if jumlah_noise != 190:
    raise ValueError(
        f"Jumlah noise tidak sesuai kandidat A: {jumlah_noise}"
    )

print("\nValidasi hasil Kandidat A: BERHASIL")

# ------------------------------------------------------------
# 6. EVALUASI MODEL FINAL
# ------------------------------------------------------------

mask_cluster = labels != -1

labels_non_noise = labels[mask_cluster]
coordinates_non_noise = coordinates_rad[mask_cluster]

distance_matrix = haversine_distances(
    coordinates_non_noise
)

distance_matrix_km = distance_matrix * EARTH_RADIUS_KM

silhouette_final = silhouette_score(
    distance_matrix_km,
    labels_non_noise,
    metric="precomputed"
)

# Konversi koordinat ke Cartesian 3D untuk DBI
lat = coordinates_non_noise[:, 0]
lon = coordinates_non_noise[:, 1]

coordinates_cartesian = np.column_stack([
    np.cos(lat) * np.cos(lon),
    np.cos(lat) * np.sin(lon),
    np.sin(lat)
])

dbi_final = davies_bouldin_score(
    coordinates_cartesian,
    labels_non_noise
)

print("\nEVALUASI MODEL FINAL")
print(f"Silhouette Haversine : {silhouette_final:.6f}")
print(f"Davies-Bouldin Index : {dbi_final:.6f}")

# ------------------------------------------------------------
# 7. MEMBUAT PROFIL CLUSTER
# ------------------------------------------------------------

profil = []

for cluster_id in cluster_labels:

    data_cluster = df_final[
        df_final["cluster"] == cluster_id
    ]

    provinsi_valid = data_cluster["provinsi"].dropna()
    kategori_valid = data_cluster["kategori"].dropna()

    provinsi_dominan = (
        provinsi_valid.mode().iloc[0]
        if not provinsi_valid.empty else "Tidak diketahui"
    )

    kategori_dominan = (
        kategori_valid.mode().iloc[0]
        if not kategori_valid.empty else "Tidak diketahui"
    )

    jumlah_anggota = len(data_cluster)

    profil.append({
        "cluster": cluster_id,
        "jumlah_destinasi": jumlah_anggota,
        "persentase_dari_seluruh_data": (
            jumlah_anggota / len(df_final) * 100
        ),
        "provinsi_dominan": provinsi_dominan,
        "jumlah_provinsi": data_cluster["provinsi"].nunique(),
        "kategori_dominan": kategori_dominan,
        "jumlah_kota_kabupaten": (
            data_cluster["kota_kabupaten"].nunique()
        )
    })

df_profil = pd.DataFrame(profil)

# ------------------------------------------------------------
# 8. MENYIMPAN HASIL CLUSTERING DAN NOISE
# ------------------------------------------------------------

df_final.to_csv(
    os.path.join(OUTPUT_DIR, "hasil_dbscan_final.csv"),
    index=False,
    encoding="utf-8-sig"
)

df_profil.to_csv(
    os.path.join(OUTPUT_DIR, "profil_cluster_final.csv"),
    index=False,
    encoding="utf-8-sig"
)

df_noise = df_final[df_final["cluster"] == -1].copy()

df_noise.to_csv(
    os.path.join(OUTPUT_DIR, "destinasi_noise.csv"),
    index=False,
    encoding="utf-8-sig"
)

# ------------------------------------------------------------
# 9. MENYIMPAN MODEL DAN METADATA
# ------------------------------------------------------------

joblib.dump(
    model_final,
    os.path.join(OUTPUT_DIR, "dbscan_geografis_final.pkl")
)

metadata = {
    "nama_model": "DBSCAN Geografis",
    "status": "Model Final",
    "eps_km": EPS_KM,
    "eps_radian": EPS_RAD,
    "min_samples": MIN_SAMPLES,
    "metric": "haversine",
    "algorithm": "ball_tree",
    "random_state": None,
    "jumlah_data": len(df_final),
    "jumlah_cluster": jumlah_cluster,
    "jumlah_destinasi_tercluster": jumlah_tercluster,
    "jumlah_noise": jumlah_noise,
    "persentase_noise": jumlah_noise / len(df_final) * 100,
    "silhouette_haversine": float(silhouette_final),
    "davies_bouldin_index": float(dbi_final)
}

with open(
    os.path.join(OUTPUT_DIR, "metadata_model.json"),
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)

# ------------------------------------------------------------
# 10. RINGKASAN MODEL FINAL
# ------------------------------------------------------------

df_ringkasan = pd.DataFrame([metadata])

df_ringkasan.to_csv(
    os.path.join(OUTPUT_DIR, "ringkasan_model_final.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("FINALISASI DBSCAN SELESAI")
print("=" * 65)

print("\nPROFIL CLUSTER:")
print(df_profil.to_string(index=False))

print("\nFILE TERSIMPAN DI:")
print(OUTPUT_DIR)

print("\nDaftar file:")
for nama_file in sorted(os.listdir(OUTPUT_DIR)):
    print("-", nama_file)

print("\nModel DBSCAN Geografis Kandidat A berhasil difinalisasi.")
