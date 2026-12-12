
# ============================================================
# VISUALISASI DAN PEMERIKSAAN KANDIDAT OPTICS B & C
# NUSA MERIDIAN
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import folium

from sklearn.cluster import OPTICS

# ============================================================
# 1. DIREKTORI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "data"
    / "wisata_indonesia_scope_final.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "hasil"
    / "optics_geografis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# 2. BACA DATASET
# ============================================================

df = pd.read_csv(DATA_FILE)

df["latitude"] = pd.to_numeric(
    df["latitude"],
    errors="coerce"
)

df["longitude"] = pd.to_numeric(
    df["longitude"],
    errors="coerce"
)

df = df.dropna(
    subset=["latitude", "longitude"]
).copy()

df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
].copy()

df = df.reset_index(drop=True)

coordinates = np.radians(
    df[["latitude", "longitude"]].to_numpy()
)

print("=" * 60)
print("PEMERIKSAAN KANDIDAT OPTICS B DAN C")
print("=" * 60)

print("Jumlah destinasi:", len(df))

# ============================================================
# 3. KONFIGURASI KANDIDAT
# ============================================================

candidates = {
    "B": {
        "min_samples": 10,
        "xi": 0.03,
        "min_cluster_size": 0.05
    },
    "C": {
        "min_samples": 8,
        "xi": 0.03,
        "min_cluster_size": 0.05
    }
}

colors = [
    "red",
    "blue",
    "green",
    "purple",
    "orange",
    "darkred",
    "cadetblue",
    "darkgreen",
    "pink",
    "darkblue",
    "gray"
]

# ============================================================
# 4. JALANKAN DUA KANDIDAT
# ============================================================

for candidate_name, params in candidates.items():

    print("\nMemproses Kandidat", candidate_name)

    model = OPTICS(
        min_samples=params["min_samples"],
        max_eps=np.inf,
        metric="haversine",
        algorithm="ball_tree",
        cluster_method="xi",
        xi=params["xi"],
        min_cluster_size=params["min_cluster_size"],
        n_jobs=-1
    )

    labels = model.fit_predict(coordinates)

    result = df.copy()

    result["cluster_optics"] = labels

    # --------------------------------------------------------
    # SIMPAN LABEL CLUSTER
    # --------------------------------------------------------

    csv_path = (
        OUTPUT_DIR
        / f"optics_kandidat_{candidate_name}.csv"
    )

    result.to_csv(
        csv_path,
        index=False
    )

    # --------------------------------------------------------
    # REKAP JUMLAH ANGGOTA SETIAP CLUSTER
    # --------------------------------------------------------

    cluster_summary = (
        result.groupby("cluster_optics")
        .agg(
            jumlah_destinasi=("nama_wisata", "count")
        )
        .reset_index()
    )

    cluster_summary["status"] = (
        cluster_summary["cluster_optics"]
        .apply(
            lambda x: "Noise" if x == -1 else "Cluster"
        )
    )

    summary_path = (
        OUTPUT_DIR
        / f"rekap_cluster_optics_{candidate_name}.csv"
    )

    cluster_summary.to_csv(
        summary_path,
        index=False
    )

    # --------------------------------------------------------
    # REKAP PROVINSI DALAM SETIAP CLUSTER
    # --------------------------------------------------------

    province_summary = (
        result.groupby(
            ["cluster_optics", "provinsi"],
            dropna=False
        )
        .size()
        .reset_index(name="jumlah_destinasi")
    )

    province_path = (
        OUTPUT_DIR
        / f"rekap_provinsi_optics_{candidate_name}.csv"
    )

    province_summary.to_csv(
        province_path,
        index=False
    )

    # --------------------------------------------------------
    # PEMBUATAN PETA
    # --------------------------------------------------------

    center_lat = result["latitude"].median()
    center_lon = result["longitude"].median()

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=5,
        tiles="OpenStreetMap"
    )

    for _, row in result.iterrows():

        cluster = int(row["cluster_optics"])

        if cluster == -1:
            color = "gray"
            label = "Noise"
        else:
            color = colors[
                cluster % len(colors)
            ]
            label = f"Cluster {cluster + 1}"

        tooltip = (
            f"Destinasi: {row['nama_wisata']}<br>"
            f"Provinsi: {row.get('provinsi', '-')}"
            f"<br>Kelompok: {label}"
        )

        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=4,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            weight=1,
            tooltip=tooltip
        ).add_to(m)

    map_path = (
        OUTPUT_DIR
        / f"peta_optics_kandidat_{candidate_name}.html"
    )

    m.save(str(map_path))

    # --------------------------------------------------------
    # RINGKASAN TERMINAL
    # --------------------------------------------------------

    cluster_count = len(
        set(labels) - {-1}
    )

    noise_count = int(
        np.sum(labels == -1)
    )

    print("Jumlah cluster:", cluster_count)
    print("Jumlah noise:", noise_count)
    print("Data ter-cluster:", len(result) - noise_count)

    print("CSV label:", csv_path)
    print("CSV rekap cluster:", summary_path)
    print("CSV rekap provinsi:", province_path)
    print("Peta:", map_path)

print("\n" + "=" * 60)
print("PEMERIKSAAN KANDIDAT B DAN C SELESAI")
print("=" * 60)