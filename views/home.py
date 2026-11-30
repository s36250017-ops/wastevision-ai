import streamlit as st

from wastevision import ui
from wastevision.config import CLASS_COLORS, CLASS_ID_LABEL, CLASS_NAMES


def render():
    st.markdown(
        f'<div class="hero"><div class="brand"><div class="mark">{ui.LOGO}</div></div><br>'
        '<span class="badge">SMART WASTE DETECTION SYSTEM</span><h1>WasteVision AI</h1>'
        '<p>Aplikasi Computer Vision yang menemukan sampah pada gambar, kamera, dan video, '
        'menandai lokasinya dengan bounding box, serta menampilkan jenis dan confidence score.</p></div>',
        unsafe_allow_html=True)
    detector, _ = ui.get_detector()
    a, b, c = st.columns(3)
    ui.stat(a, "🏷️", "Kelas sampah", len(CLASS_NAMES), "target deteksi")
    ui.stat(b, "🧭", "Mode input", 3, "gambar, kamera, video")
    ui.stat(c, "🧠", "Status model", "Siap" if detector else "Belum ada", "models/best.pt")

    left, right = st.columns(2)
    with left:
        ui.card("🎯 Tujuan", "<ul><li>Mengidentifikasi jenis sampah secara otomatis.</li>"
                "<li>Menunjukkan lokasi objek dengan bounding box.</li>"
                "<li>Menampilkan tingkat keyakinan prediksi.</li>"
                "<li>Membantu pengguna mengenali kategori sampah.</li></ul>")
    with right:
        ui.card("✨ Fitur", "<ul><li><b>Image Prediction</b>: unggah JPG/PNG, unduh hasil, "
                "dan lihat panduan pemilahan.</li>"
                "<li><b>Real-Time Detection</b>: kamera lewat browser.</li>"
                "<li><b>Video Detection</b>: unggah video pendek.</li>"
                "<li><b>Dashboard</b>: statistik dari penggunaan nyata.</li>"
                "<li><b>Model Insight</b>: hasil evaluasi data test.</li>"
                "<li><b>Panduan & Tentang</b>: cara pakai, tips, dan atribusi.</li></ul>")

    chips = "".join(
        f'<span style="display:inline-block;margin:4px 6px 4px 0;padding:7px 14px;border-radius:99px;'
        f'border:2px solid {CLASS_COLORS[n]};font-weight:600">{n} · {CLASS_ID_LABEL[n]}</span>'
        for n in CLASS_NAMES)
    ui.card("♻️ Kategori yang dideteksi", chips)
    ui.card("🛠️ Teknologi", "<p>Python · Streamlit · Ultralytics YOLO · PyTorch · OpenCV · "
            "streamlit-webrtc · Kaggle · Google Colab · GitHub · Streamlit Community Cloud</p>")
    st.info("Prediksi model bisa salah. Periksa kembali sebelum membuang atau memilah sampah, "
            "terutama untuk benda berbahaya yang tidak termasuk enam kelas ini.")