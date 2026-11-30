"""Gaya visual dan komponen bersama (terinspirasi tata letak dashboard ReturnGuard)."""
import html
import uuid

import streamlit as st

from .config import DEFAULT_CONF, DEFAULT_IOU, MODEL_PATH
from .detector import Detector, ModelError

LOGO = """<svg width="30" height="30" viewBox="0 0 32 32" fill="none" stroke="#fff"
stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-label="Logo WasteVision AI">
<path d="M4 10V4h6M22 4h6v6M28 22v6h-6M10 28H4v-6"/><path d="M10 21c0-7 5-11 13-11 0 8-4 12-9 12-2 0-4-1-4-1z"/>
<path d="M9 23c3-4 6-6 9-8"/></svg>"""

CSS = """<style>
.stApp{background:#F4F7F6}
[data-testid="stSidebar"]{background:#FBFDFC;border-right:1px solid #E3EBE7}
.block-container{max-width:1180px;padding-top:2.5rem}
.card{background:#fff;border:1px solid #E6EDEA;border-radius:18px;padding:22px 24px;
  box-shadow:0 6px 20px rgba(16,60,45,.06);margin-bottom:16px;color:#1F2A27}
.card h4{margin:0 0 8px 0;padding:0;color:#0F1F1A}
.card p,.card li{color:#40524B;line-height:1.65}
.brand{display:flex;gap:12px;align-items:center}
.brand .mark{width:50px;height:50px;border-radius:14px;display:grid;place-items:center;
  background:linear-gradient(135deg,#0B7A55,#18B6A0);flex:none}
.brand b{font-size:1.05rem;color:#0F1F1A}.brand small{display:block;color:#6B7C75}
.hero{border-radius:24px;padding:44px 46px;color:#fff;margin-bottom:20px;
  background:radial-gradient(circle at 85% 15%,rgba(255,255,255,.22),transparent 38%),
  linear-gradient(125deg,#073B35 0%,#0B7A55 55%,#17AFA0 100%);box-shadow:0 18px 40px rgba(11,122,85,.22)}
.hero .badge{display:inline-block;border:1px solid rgba(255,255,255,.35);background:rgba(255,255,255,.12);
  border-radius:99px;padding:6px 16px;font-size:.78rem;font-weight:700;letter-spacing:.06em}
.hero h1{color:#fff;font-size:clamp(2rem,5vw,3.2rem);margin:14px 0 8px;padding:0}
.hero p{max-width:760px;font-size:1.06rem;line-height:1.7;color:#E7F6F1;margin:0}
.stat .label{font-size:.74rem;font-weight:700;letter-spacing:.06em;color:#66786F;text-transform:uppercase}
.stat .value{font-size:2.1rem;font-weight:800;color:#0F1F1A;margin-top:6px;overflow-wrap:anywhere}
.stat .hint{font-size:.8rem;color:#7A8A84}
.row{display:flex;justify-content:space-between;gap:8px;font-size:.88rem;padding:4px 0;color:#40524B}
@media(max-width:640px){.hero{padding:28px 22px}}
</style>"""


def card(title: str, body_html: str):
    st.markdown(f'<div class="card"><h4>{html.escape(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def stat(column, icon: str, label: str, value, hint: str = ""):
    column.markdown(
        f'<div class="card stat"><div class="label">{icon} {html.escape(label)}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        f'<div class="hint">{html.escape(hint)}&nbsp;</div></div>', unsafe_allow_html=True)


def page_title(title: str, subtitle: str):
    st.title(title)
    st.caption(subtitle)


def session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex
    return st.session_state.session_id


@st.cache_resource(show_spinner="Memuat model...")
def _load_detector(path: str, modified: float) -> Detector:
    return Detector(path)


def get_detector():
    """Kembalikan (detector, pesan_error). Tidak pernah membuat deteksi palsu."""
    if not MODEL_PATH.is_file():
        return None, "File models/best.pt belum ada."
    try:
        return _load_detector(str(MODEL_PATH), MODEL_PATH.stat().st_mtime), None
    except ModelError as exc:
        return None, str(exc)
    except Exception as exc:  # file rusak, versi tidak cocok, dependensi hilang
        return None, f"Model gagal dimuat: {exc}"


def require_detector():
    detector, error = get_detector()
    if detector is None:
        st.warning(f"**Deteksi belum tersedia.** {error}\n\nLatih model dengan "
                   "`notebooks/WasteVision_Training.ipynb`, lalu letakkan hasilnya di folder `models/`.")
        st.stop()
    return detector


def threshold_controls(prefix: str):
    left, right = st.columns(2)
    conf = left.slider("Confidence minimum", 0.05, 0.95, DEFAULT_CONF, 0.05, key=f"{prefix}_conf",
                       help="Naikkan jika banyak kotak palsu; turunkan jika objek terlewat.")
    iou = right.slider("Ambang IoU (NMS)", 0.10, 0.90, DEFAULT_IOU, 0.05, key=f"{prefix}_iou",
                       help="Pada model end-to-end seperti YOLO26, pengaruhnya bisa tidak ada.")
    return conf, iou
