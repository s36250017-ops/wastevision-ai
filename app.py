"""WasteVision AI — Smart Waste Detection System.  Jalankan: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="WasteVision AI", page_icon="♻️", layout="wide")

from wastevision import stats, ui  # noqa: E402
from views import dashboard, guide, home, image_prediction, model_insight, realtime, video_page  # noqa: E402

# AGPL-3.0: pengguna aplikasi harus bisa memperoleh kode sumbernya.
SOURCE_URL = "https://github.com/s36250017-ops/wastevision-ai"

PAGES = {
    "🏠 Home": home.render,
    "📈 Dashboard": dashboard.render,
    "🖼️ Image Prediction": image_prediction.render,
    "📷 Real-Time Detection": realtime.render,
    "🎬 Video Detection": video_page.render,
    "🧠 Model Insight": model_insight.render,
    "📖 Panduan & Tentang": guide.render,
}

st.markdown(ui.CSS, unsafe_allow_html=True)
with st.sidebar:
    st.markdown(f'<div class="card brand"><div class="mark">{ui.LOGO}</div><div><b>WasteVision AI</b>'
                '<small>Smart waste detection</small></div></div>', unsafe_allow_html=True)
    choice = st.radio("MENU", list(PAGES), key="menu")
    status_box = st.empty()
    # Ditulis sebelum halaman dijalankan, agar tetap tampil walau halaman memanggil st.stop().
    source_box = st.container()
    source_box.markdown(f"[💻 Kode sumber]({SOURCE_URL}) · Lisensi AGPL-3.0")

PAGES[choice]()

# Digambar setelah halaman agar angka sesi sudah terbaru.
detector, _ = ui.get_detector()
count = len(stats.load(ui.session_id()))
status_box.markdown(
    '<div class="card"><div class="stat"><div class="label">Status</div></div>'
    f'<div class="row"><span>{"🟢" if detector else "🔴"} Model</span>'
    f'<b>{"Loaded" if detector else "Belum tersedia"}</b></div>'
    f'<div class="row"><span>Analisis sesi ini</span><b>{count}</b></div></div>', unsafe_allow_html=True)