
import streamlit as st


# =====================================================
# MENU NAVIGASI
# =====================================================

MENU_ITEMS = [
    "Beranda",
    "Peta Wisata",
    "Jelajahi Destinasi",
    "Analisis Cluster",
    "Rekomendasi Wisata",
    "Statistik Wisata",
    "Tambah Destinasi",
    "Tentang Proyek",
]


# =====================================================
# SIDEBAR UTAMA
# =====================================================

def render_sidebar(user_name, user_email):

    with st.sidebar:

        # Identitas aplikasi
        st.markdown(
            """
            <div style="padding: 12px 0 20px 0;">
                <div style="
                    color: #FFFFFF;
                    font-size: 21px;
                    font-weight: 800;
                    letter-spacing: 1px;
                ">
                    🌏 NUSA MERIDIAN
                </div>

                <div style="
                    color: #8ED8C9;
                    font-size: 9px;
                    font-weight: 700;
                    letter-spacing: 1.2px;
                    margin-top: 6px;
                ">
                    DISCOVER A WORLD OF WONDERS
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.divider()

        # Navigasi
        st.caption("NAVIGASI UTAMA")

        selected_page = st.radio(
            "Pilih halaman",
            MENU_ITEMS,
            key="main_navigation",
            label_visibility="collapsed"
        )

        st.divider()

        # Informasi akun
        st.caption("AKUN PENGGUNA")

        st.markdown(
            f"**{user_name or 'Pengguna'}**"
        )

        st.caption(user_email or "")

        # Tombol logout
        logout_clicked = st.button(
            "Keluar",
            use_container_width=True,
            key="sidebar_logout"
        )

        # Footer
        st.markdown(
            """
            <div style="
                padding-top: 24px;
                color: #B9D0D0;
                font-size: 10px;
                text-align: center;
                line-height: 1.7;
            ">
                NUSA MERIDIAN<br>
                Geographic Exploration and Tourism Discovery
            </div>
            """,
            unsafe_allow_html=True
        )

    return selected_page, logout_clicked
