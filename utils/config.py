
from pathlib import Path


# ==========================================
# LOKASI DIREKTORI
# ==========================================

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = APP_DIR.parent

ASSETS_DIR = PROJECT_DIR / "assets"
DATA_DIR = PROJECT_DIR / "data"
RESULT_DIR = PROJECT_DIR / "hasil"


# ==========================================
# IDENTITAS APLIKASI
# ==========================================

APP_NAME = "NUSA MERIDIAN"

APP_TAGLINE = (
    "ACROSS EVERY MERIDIAN, "
    "DISCOVER A WORLD OF WONDERS."
)

APP_DESCRIPTION = (
    "Platform eksplorasi pariwisata Indonesia "
    "berbasis informasi geografis dan analisis data."
)


# ==========================================
# LOGO
# ==========================================

LOGO_PATH = ASSETS_DIR / "logo_nusa_meridian.webp"
LOGO_ICON_PATH = ASSETS_DIR / "nusa_meridian_symbol.webp"


# ==========================================
# DATASET PENELITIAN
# ==========================================

FINAL_DATASET_PATH = (
    DATA_DIR / "wisata_indonesia_scope_final.csv"
)

TOTAL_DESTINATIONS = 565
TOTAL_KMEANS_CLUSTERS = 11
TOTAL_CLUSTERING_ALGORITHMS = 4
