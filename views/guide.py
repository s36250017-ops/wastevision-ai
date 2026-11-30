import streamlit as st

from wastevision import ui
from wastevision.config import CLASS_NAMES
from wastevision.waste_guide import render_waste_guide

# Sama dengan SOURCE_URL di app.py (AGPL-3.0 mewajibkan kode sumber dapat diakses).
SOURCE_URL = "https://github.com/s36250017-ops/wastevision-ai"


def render():
    ui.page_title("Panduan & Tentang",
                  "Cara memakai WasteVision AI, tips agar hasil lebih akurat, dan atribusi teknologi.")

    left, right = st.columns(2)
    with left:
        ui.card("🚀 Cara memakai",
                "<ol>"
                "<li><b>Image Prediction</b>: unggah foto JPG/PNG, atur ambang confidence, "
                "lalu klik <i>Mulai Deteksi</i>.</li>"
                "<li><b>Real-Time Detection</b>: buka halaman ini, klik Start, dan izinkan "
                "akses kamera di browser.</li>"
                "<li><b>Video Detection</b>: unggah video pendek (misalnya MP4) lalu tunggu "
                "pemrosesan selesai.</li>"
                "<li><b>Dashboard</b>: lihat statistik dari deteksi yang sudah dilakukan.</li>"
                "<li><b>Model Insight</b>: lihat hasil evaluasi model pada data test.</li>"
                "</ol>")
    with right:
        ui.card("📸 Tips agar hasil lebih akurat",
                "<ul>"
                "<li>Gunakan pencahayaan yang cukup dan hindari foto yang buram.</li>"
                "<li>Dekatkan kamera sampai objek terlihat jelas, tetapi tidak terpotong.</li>"
                "<li>Usahakan latar belakang tidak terlalu ramai.</li>"
                "<li>Jika tidak ada yang terdeteksi, turunkan ambang confidence.</li>"
                "<li>Jika banyak salah deteksi, naikkan ambang confidence.</li>"
                "<li>Benda yang rusak, kotor, atau sebagian tertutup lebih sulit dikenali.</li>"
                "</ul>")

    ui.card("⚠️ Batasan penting",
            "<ul>"
            "<li>Prediksi model bisa salah, terutama pada objek yang jarang muncul saat training.</li>"
            f"<li>Model hanya mengenali {len(CLASS_NAMES)} kelas. Benda lain, termasuk sampah "
            "berbahaya (baterai, elektronik, bahan kimia), tidak ikut dideteksi.</li>"
            "<li>Statistik di Dashboard dihitung dari penggunaan aplikasi dan dapat kembali ke nol "
            "saat aplikasi di-restart.</li>"
            "<li>Aplikasi ini tidak menyimpan gambar yang kamu unggah.</li>"
            "</ul>")

    # Panduan pemilahan untuk seluruh kelas yang dikenali model
    render_waste_guide(CLASS_NAMES)

    ui.card("📚 Atribusi & lisensi",
            "<ul>"
            "<li><b>Ultralytics YOLO</b> (lisensi AGPL-3.0) untuk model deteksi objek.</li>"
            "<li><b>PyTorch</b>, <b>OpenCV</b>, <b>Streamlit</b>, dan <b>streamlit-webrtc</b> "
            "sebagai komponen aplikasi.</li>"
            "<li>Dataset dari <b>Kaggle</b>. Nama dataset dan lisensinya tertulis di "
            "<code>docs/TAHAP1_DATASET.md</code> pada repositori.</li>"
            f'<li>Kode sumber: <a href="{SOURCE_URL}" target="_blank">GitHub</a>.</li>'
            "</ul>")