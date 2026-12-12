import math
import html
import streamlit as st

from utils.data_loader import load_tourism_data


def render_destinations_page():

    st.title("🧭 Jelajahi Destinasi")
    st.write(
        "Temukan destinasi wisata Indonesia melalui pencarian "
        "dan filter berdasarkan kategori serta wilayah."
    )

    df = load_tourism_data()

    if df.empty:
        st.error("Dataset destinasi belum berhasil dimuat.")
        return

    # =================================================
    # FILTER DAN PENCARIAN
    # =================================================

    search_col, category_col, province_col = st.columns(
        [2, 1, 1]
    )

    with search_col:
        keyword = st.text_input(
            "Cari destinasi",
            placeholder="Nama wisata, kota, atau deskripsi...",
            key="destination_keyword",
        )

    categories = sorted(
        df["kategori"].dropna().astype(str).unique().tolist()
    )

    provinces = sorted(
        df["provinsi"].dropna().astype(str).unique().tolist()
    )

    with category_col:
        selected_category = st.selectbox(
            "Kategori",
            ["Semua Kategori"] + categories,
            key="destination_category",
        )

    with province_col:
        selected_province = st.selectbox(
            "Provinsi",
            ["Semua Provinsi"] + provinces,
            key="destination_province",
        )

    filtered = df.copy()

    if selected_category != "Semua Kategori":
        filtered = filtered[
            filtered["kategori"].astype(str) == selected_category
        ]

    if selected_province != "Semua Provinsi":
        filtered = filtered[
            filtered["provinsi"].astype(str) == selected_province
        ]

    if keyword.strip():

        query = keyword.strip().casefold()

        searchable = [
            "nama_wisata",
            "kategori",
            "provinsi",
            "kota_kabupaten",
            "alamat",
            "deskripsi",
        ]

        mask = filtered[searchable].fillna("").astype(str).apply(
            lambda column: column.str.casefold().str.contains(
                query,
                regex=False,
            )
        ).any(axis=1)

        filtered = filtered[mask]

    # =================================================
    # RINGKASAN HASIL
    # =================================================

    st.divider()

    st.markdown(
        f"**{len(filtered):,} destinasi ditemukan** dari "
        f"{len(df):,} destinasi penelitian."
    )

    if filtered.empty:
        st.info(
            "Destinasi tidak ditemukan. Coba ubah kata kunci "
            "atau pilihan filter."
        )
        return

    # =================================================
    # PAGINATION
    # =================================================

    per_page = 12
    total_pages = max(1, math.ceil(len(filtered) / per_page))

    if "destination_page_number" not in st.session_state:
        st.session_state.destination_page_number = 1

    current_page = min(
        st.session_state.destination_page_number,
        total_pages,
    )

    start = (current_page - 1) * per_page
    page_df = filtered.iloc[start:start + per_page]

    # =================================================
    # KARTU DESTINASI
    # =================================================

    for start_index in range(0, len(page_df), 3):

        columns = st.columns(3)

        rows = page_df.iloc[start_index:start_index + 3]

        for offset, (_, row) in enumerate(rows.iterrows()):

            with columns[offset]:

                with st.container(border=True):

                    category = html.escape(
                        str(row.get("kategori", "Kategori tidak tersedia"))
                    )

                    destination_name = str(row["nama_wisata"])
                    safe_name = html.escape(destination_name)

                    st.caption(category.title())

                    st.markdown(f"### {safe_name}")

                    location_parts = [
                        str(row.get("kota_kabupaten", "")).strip(),
                        str(row.get("provinsi", "")).strip(),
                    ]

                    location = ", ".join(
                        part for part in location_parts
                        if part and part.lower() != "nan"
                    )

                    st.write(
                        f"📍 {location or 'Lokasi tidak tersedia'}"
                    )

                    description = str(
                        row.get("deskripsi", "")
                    ).strip()

                    if (
                        not description
                        or description.lower() == "nan"
                        or description.lower() == "deskripsi tidak ditemukan"
                    ):
                        description = (
                            "Informasi deskripsi destinasi belum tersedia."
                        )

                    st.write(
                        description[:180]
                        + ("..." if len(description) > 180 else "")
                    )

                    if st.button(
                        "Lihat Detail",
                        key=f"detail_{start_index}_{offset}",
                        use_container_width=True,
                    ):
                        st.session_state.selected_destination_name = (
                            destination_name
                        )
                        st.rerun()

    # =================================================
    # NAVIGASI HALAMAN
    # =================================================

    st.divider()

    previous_col, page_col, next_col = st.columns([1, 2, 1])

    with previous_col:

        if st.button(
            "← Sebelumnya",
            disabled=current_page <= 1,
            use_container_width=True,
        ):
            st.session_state.destination_page_number = (
                current_page - 1
            )
            st.rerun()

    with page_col:

        st.markdown(
            f"<div style='text-align:center;padding:8px'>"
            f"Halaman {current_page} dari {total_pages}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with next_col:

        if st.button(
            "Berikutnya →",
            disabled=current_page >= total_pages,
            use_container_width=True,
        ):
            st.session_state.destination_page_number = (
                current_page + 1
            )
            st.rerun()

    # =================================================
    # DETAIL DESTINASI
    # =================================================

    selected_name = st.session_state.get(
        "selected_destination_name"
    )

    if selected_name:

        selected_rows = df[
            df["nama_wisata"] == selected_name
        ]

        if not selected_rows.empty:

            row = selected_rows.iloc[0]

            st.divider()
            st.subheader("Detail Destinasi")
            st.markdown(f"## {html.escape(str(row['nama_wisata']))}")

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:
                st.write(f"**Kategori:** {row['kategori']}")
                st.write(f"**Provinsi:** {row['provinsi']}")
                st.write(f"**Kabupaten/Kota:** {row['kota_kabupaten']}")
                st.write(f"**Alamat:** {row['alamat']}")

            with detail_col2:
                st.write(f"**Latitude:** {row['latitude']}")
                st.write(f"**Longitude:** {row['longitude']}")

            st.write("**Deskripsi**")
            st.write(row["deskripsi"])

            map_url = (
                "https://www.google.com/maps/search/?api=1&query="
                f"{row['latitude']},{row['longitude']}"
            )

            st.link_button(
                "Lihat lokasi di Google Maps",
                map_url,
            )

            if st.button(
                "Tutup Detail",
                key="close_destination_detail",
            ):
                st.session_state.pop(
                    "selected_destination_name", None
                )
                st.rerun()