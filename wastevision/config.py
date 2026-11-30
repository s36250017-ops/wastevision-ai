from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best.pt"
METRICS_PATH = ROOT / "models" / "metrics.json"
REPORTS_DIR = ROOT / "models" / "reports"
DB_PATH = ROOT / "data" / "wastevision.db"
TIMEZONE = "Asia/Jakarta"

# Urutan = class ID pada training (lihat training/dataset_utils.py).
CLASS_NAMES = ["Organic", "Cardboard", "Glass", "Metal", "Paper", "Plastic"]
CLASS_COLORS = {  # hex, dipakai untuk bounding box dan grafik
    "Organic": "#2E9E4F", "Cardboard": "#A86B2D", "Glass": "#0E9FB5",
    "Metal": "#64748B", "Paper": "#D9A300", "Plastic": "#E5484D",
}
CLASS_ID_LABEL = {
    "Organic": "Organik", "Cardboard": "Kardus", "Glass": "Kaca",
    "Metal": "Logam", "Paper": "Kertas", "Plastic": "Plastik",
}

DEFAULT_CONF = 0.35
DEFAULT_IOU = 0.50
IMAGE_SIZE = 640
MAX_IMAGE_SIDE = 1920
MAX_VIDEO_SECONDS = 60

# Batas upload, untuk menjaga pemakaian memori server.
MAX_IMAGE_MB = 10
MAX_VIDEO_MB = 50  # samakan dengan maxUploadSize di .streamlit/config.toml
MAX_IMAGE_PIXELS = 50_000_000  # file kecil pun bisa beresolusi sangat besar


def size_error(size_bytes: int, limit_mb: int) -> str | None:
    """Kembalikan pesan jika file kosong atau melebihi batas; None jika aman."""
    if size_bytes == 0:
        return "File kosong."
    if size_bytes > limit_mb * 1024 * 1024:
        return f"Ukuran file {size_bytes / 1024 / 1024:.1f} MB melebihi batas {limit_mb} MB."
    return None
