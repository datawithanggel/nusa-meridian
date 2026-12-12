import streamlit as st
import folium

from streamlit_folium import st_folium
from utils.data_loader import load_tourism_data


def render_map_page():

    st.title("🗺️ Peta Wisata Indonesia")
    st.write(
        "Jelajahi persebaran destinasi wisata Indonesia "
        "berdasarkan lokasi geografis."
    )

    # ==========================================
    # MEMUAT DATA
    # ==========================================

    df = load_tourism_data()

    if df.empty:
        st.warning("Data destinasi belum tersedia.")
        return

    map_df = df.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    if map_df.empty:
        st.warning("Tidak ada koordinat destinasi yang valid.")
        return

    # ==========================================
    # FILTER
    # ==========================================

    col1, col2 = st.columns(2)

    provinces = sorted(
        map_df["provinsi"].dropna().unique().tolist()
    )

    categories = sorted(
        map_df["kategori"].dropna().unique().tolist()
    )

    with col1:
        selected_province = st.selectbox(
            "Pilih Provinsi",
            ["Semua Provinsi"] + provinces,
            key="map_province",
        )

    with col2:
        selected_category = st.selectbox(
            "Pilih Kategori",
            ["Semua Kategori"] + categories,
            key="map_category",
        )

    if selected_province != "Semua Provinsi":
        map_df = map_df[
            map_df["provinsi"] == selected_province
        ]

    if selected_category != "Semua Kategori":
        map_df = map_df[
            map_df["kategori"] == selected_category
        ]

    st.divider()

    st.metric(
        "Destinasi pada Peta",
        len(map_df),
    )

    if map_df.empty:
        st.info("Tidak ada destinasi sesuai filter.")
        return

    # ==========================================
    # MEMBUAT PETA
    # ==========================================

    center_lat = map_df["latitude"].mean()
    center_lon = map_df["longitude"].mean()

    tourism_map = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=5,
        tiles="CartoDB positron",
        control_scale=True,
    )

    marker_group = folium.FeatureGroup(
        name="Destinasi Wisata"
    )

    for _, row in map_df.iterrows():

        name = str(row["nama_wisata"])
        category = str(row["kategori"])
        province = str(row.get("provinsi", "-"))
        city = str(row.get("kota_kabupaten", "-"))
        address = str(row.get("alamat", "-"))

        popup_html = f"""
        <div style="width:230px">
            <b>{name}</b><br>
            <hr>
            Kategori: {category}<br>
            Kabupaten/Kota: {city}<br>
            Provinsi: {province}<br>
            Alamat: {address}
        </div>
        """

        folium.Marker(
            location=[
                float(row["latitude"]),
                float(row["longitude"]),
            ],
            tooltip=name,
            popup=folium.Popup(
                popup_html,
                max_width=300,
            ),
            icon=folium.Icon(
                color="green",
                icon="info-sign",
            ),
        ).add_to(marker_group)

    marker_group.add_to(tourism_map)

    folium.LayerControl().add_to(tourism_map)

    # ==========================================
    # TAMPILKAN PETA
    # ==========================================

    st_folium(
        tourism_map,
        width=None,
        height=600,
        use_container_width=True,
        key="nusa_tourism_map",
    )

    st.caption(
        "Peta menampilkan destinasi dari dataset penelitian "
        "NUSA MERIDIAN berdasarkan koordinat geografis."
    )