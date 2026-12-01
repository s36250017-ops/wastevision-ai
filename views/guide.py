import streamlit as st

from wastevision import ui
from wastevision.config import CLASS_NAMES
from wastevision.waste_guide import render_waste_guide

# Sama dengan SOURCE_URL di app.py (AGPL-3.0 mewajibkan kode sumber dapat diakses).
SOURCE_URL = "https://github.com/s36250017-ops/wastevision-ai"
DATASET_URL = "https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection"
DATASET_ORIGIN_URL = "https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2"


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
            "<li>Model dilatih pada dataset publik, jadi hasil pada foto atau webcam Anda sendiri "
            "bisa lebih rendah daripada angka evaluasi di Model Insight.</li>"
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
            "<li><b>Dataset:</b> "
            f'<a href="{DATASET_URL}" target="_blank">&ldquo;Garbage Detection &ndash; 6 Waste Categories&rdquo;</a> '
            "(Viswa Prakash, Kaggle), berasal dari "
            f'<a href="{DATASET_ORIGIN_URL}" target="_blank">&ldquo;GARBAGE CLASSIFICATION 3&rdquo;</a> '
            "(Material Identification, Roboflow Universe). Lisensi "
            '<a href="https://creativecommons.org/licenses/by/4.0/" target="_blank">CC BY 4.0</a>. '
            "Perubahan: validasi label dan pengecualian 17 gambar yang gagal validasi, "
            "pengelompokan gambar yang mirip, pembagian ulang train/validation/test (70/20/10) "
            "tanpa kebocoran antar-split, serta penamaan Biodegradable menjadi Organic.</li>"
            "<li><b>Ultralytics YOLO</b> (lisensi AGPL-3.0) untuk model deteksi objek.</li>"
            "<li><b>PyTorch</b>, <b>OpenCV</b>, <b>Streamlit</b>, dan <b>streamlit-webrtc</b> "
            "sebagai komponen aplikasi.</li>"
            f'<li>Kode sumber: <a href="{SOURCE_URL}" target="_blank">GitHub</a>.</li>'
            "</ul>")