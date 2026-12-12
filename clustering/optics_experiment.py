
# ============================================================
# EKSPERIMEN OPTICS - CLUSTERING GEOGRAFIS NUSA MERIDIAN
# ============================================================

from pathlib import Path
import itertools
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import OPTICS
from sklearn.metrics import pairwise_distances, silhouette_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. KONFIGURASI DIREKTORI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BASE_DIR.parent

DATA_FILE = BASE_DIR / "data" / "wisata_indonesia_scope_final.csv"

OUTPUT_DIR = BASE_DIR / "hasil" / "optics_geografis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EARTH_RADIUS_KM = 6371.0

# ============================================================
# 2. MEMBACA DATASET
# ============================================================

df = pd.read_csv(DATA_FILE)

required_columns = [
    "nama_wisata",
    "latitude",
    "longitude"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan dalam dataset."
        )

df["latitude"] = pd.to_numeric(
    df["latitude"], errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"], errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

df = df.reset_index(drop=True)

# Validasi koordinat geografis
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

df = df.reset_index(drop=True)

print("=" * 65)
print("EKSPERIMEN OPTICS GEOGRAFIS")
print("=" * 65)

print(f"Jumlah data valid : {len(df)}")

if len(df) != 565:
    print(
        "PERINGATAN: Jumlah data bukan 565. "
        "Pastikan file yang digunakan adalah dataset final."
    )

# ============================================================
# 3. PERSIAPAN KOORDINAT HAVERSINE
# ============================================================

coordinates = df[
    ["latitude", "longitude"]
].to_numpy(dtype=float)

coordinates_rad = np.radians(coordinates)

# Matriks jarak geografis dalam kilometer
distance_matrix = pairwise_distances(
    coordinates_rad,
    metric="haversine"
) * EARTH_RADIUS_KM

# ============================================================
# 4. FUNGSI DAVIES-BOULDIN GEOGRAFIS
# ============================================================

def geographic_davies_bouldin(
    coordinates_rad,
    labels
):
    """
    Menghitung Davies-Bouldin Index geografis
    menggunakan jarak Haversine.

    Titik noise (-1) dikeluarkan dari evaluasi.
    """

    labels = np.asarray(labels)

    valid_labels = sorted(
        label for label in np.unique(labels)
        if label != -1
    )

    if len(valid_labels) < 2:
        return np.nan

    centroids = []
    scatters = []

    for label in valid_labels:

        cluster_points = coordinates_rad[
            labels == label
        ]

        # Konversi koordinat ke vektor satuan 3D
        lat = cluster_points[:, 0]
        lon = cluster_points[:, 1]

        x = np.cos(lat) * np.cos(lon)
        y = np.cos(lat) * np.sin(lon)
        z = np.sin(lat)

        vector = np.array([
            x.mean(),
            y.mean(),
            z.mean()
        ])

        norm = np.linalg.norm(vector)

        if norm == 0:
            return np.nan

        vector = vector / norm

        centroid_lat = np.arctan2(
            vector[2],
            np.sqrt(vector[0] ** 2 + vector[1] ** 2)
        )

        centroid_lon = np.arctan2(
            vector[1],
            vector[0]
        )

        centroid = np.array([
            centroid_lat,
            centroid_lon
        ])

        centroids.append(centroid)

        # Rata-rata jarak anggota cluster ke centroid
        scatter = pairwise_distances(
            cluster_points,
            centroid.reshape(1, -1),
            metric="haversine"
        ).mean() * EARTH_RADIUS_KM

        scatters.append(scatter)

    centroids = np.asarray(centroids)
    scatters = np.asarray(scatters)

    centroid_distances = pairwise_distances(
        centroids,
        metric="haversine"
    ) * EARTH_RADIUS_KM

    ratios = []

    for i in range(len(valid_labels)):

        cluster_ratios = []

        for j in range(len(valid_labels)):

            if i == j:
                continue

            separation = centroid_distances[i, j]

            if separation <= 0:
                return np.nan

            ratio = (
                scatters[i] + scatters[j]
            ) / separation

            cluster_ratios.append(ratio)

        ratios.append(max(cluster_ratios))

    return float(np.mean(ratios))


# ============================================================
# 5. GRID SEARCH PARAMETER OPTICS
# ============================================================

min_samples_values = [5, 6, 8, 10]

xi_values = [
    0.03,
    0.05,
    0.07
]

min_cluster_size_values = [
    0.03,
    0.05,
    0.08
]

parameter_combinations = list(
    itertools.product(
        min_samples_values,
        xi_values,
        min_cluster_size_values
    )
)

results = []
labels_by_config = {}

print("\nJumlah konfigurasi:", len(parameter_combinations))

# ============================================================
# 6. PROSES EKSPERIMEN
# ============================================================

for iteration, (
    min_samples,
    xi,
    min_cluster_size
) in enumerate(parameter_combinations, start=1):

    model = OPTICS(
        min_samples=min_samples,
        max_eps=np.inf,
        metric="haversine",
        algorithm="ball_tree",
        cluster_method="xi",
        xi=xi,
        min_cluster_size=min_cluster_size,
        n_jobs=-1
    )

    model.fit(coordinates_rad)

    labels = model.labels_

    unique_clusters = sorted(
        label for label in np.unique(labels)
        if label != -1
    )

    n_clusters = len(unique_clusters)

    noise_count = int(
        np.sum(labels == -1)
    )

    clustered_count = int(
        np.sum(labels != -1)
    )

    noise_percentage = (
        noise_count / len(df) * 100
    )

    silhouette = np.nan
    dbi = np.nan

    # Evaluasi hanya jika terdapat minimal dua cluster
    # dan jumlah anggota cukup untuk silhouette.
    if (
        n_clusters >= 2
        and clustered_count > n_clusters
    ):

        non_noise_mask = labels != -1

        valid_labels = labels[
            non_noise_mask
        ]

        valid_distances = distance_matrix[
            np.ix_(
                non_noise_mask,
                non_noise_mask
            )
        ]

        silhouette = silhouette_score(
            valid_distances,
            valid_labels,
            metric="precomputed"
        )

        dbi = geographic_davies_bouldin(
            coordinates_rad[non_noise_mask],
            valid_labels
        )

    config_id = (
        f"MS{min_samples}_"
        f"XI{xi}_"
        f"MCS{min_cluster_size}"
    )

    results.append({
        "config_id": config_id,
        "min_samples": min_samples,
        "xi": xi,
        "min_cluster_size": min_cluster_size,
        "jumlah_cluster": n_clusters,
        "jumlah_noise": noise_count,
        "jumlah_data_cluster": clustered_count,
        "noise_percentage": noise_percentage,
        "silhouette_score": silhouette,
        "davies_bouldin_index": dbi
    })

    labels_by_config[config_id] = labels.copy()

    print(
        f"[{iteration:02d}/{len(parameter_combinations)}] "
        f"{config_id} | "
        f"Cluster={n_clusters} | "
        f"Noise={noise_count} | "
        f"Silhouette={silhouette:.6f}"
        if np.isfinite(silhouette)
        else (
            f"[{iteration:02d}/{len(parameter_combinations)}] "
            f"{config_id} | "
            f"Cluster={n_clusters} | "
            f"Noise={noise_count} | "
            "Silhouette=Tidak tersedia"
        )
    )

# ============================================================
# 7. MENYIMPAN HASIL SELURUH EKSPERIMEN
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=[
        "silhouette_score",
        "davies_bouldin_index"
    ],
    ascending=[
        False,
        True
    ],
    na_position="last"
)

all_results_file = (
    OUTPUT_DIR / "hasil_optics_semua_parameter.csv"
)

results_df.to_csv(
    all_results_file,
    index=False
)

# ============================================================
# 8. MENYIMPAN KANDIDAT TERBAIK SEMENTARA
# ============================================================

valid_results = results_df.dropna(
    subset=[
        "silhouette_score",
        "davies_bouldin_index"
    ]
).copy()

if valid_results.empty:

    print(
        "\nTidak ditemukan konfigurasi "
        "dengan minimal dua cluster valid."
    )

else:

    best_candidate = valid_results.iloc[0]

    best_config_id = best_candidate["config_id"]

    df_output = df.copy()

    df_output["cluster_optics"] = (
        labels_by_config[best_config_id]
    )

    best_result_file = (
        OUTPUT_DIR / "kandidat_optics_silhouette.csv"
    )

    df_output.to_csv(
        best_result_file,
        index=False
    )

    print("\n" + "=" * 65)
    print("KANDIDAT OPTICS TERBAIK SEMENTARA")
    print("=" * 65)

    print(best_candidate.to_string())

    print("\nFile hasil seluruh eksperimen:")
    print(all_results_file)

    print("\nFile label kandidat:")
    print(best_result_file)

# ============================================================
# 9. RINGKASAN
# ============================================================

print("\n" + "=" * 65)
print("EKSPERIMEN OPTICS SELESAI")
print("=" * 65)

print(results_df.head(10).to_string(index=False))
