"""Halaman Model Insight. Semua angka dibaca dari file hasil notebook training."""
import json

import pandas as pd
import streamlit as st
import yaml

from wastevision import ui
from wastevision.config import CLASS_ID_LABEL, CLASS_NAMES, METRICS_PATH, REPORTS_DIR

DATASET_URL = "https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection"
# Catatan confusion matrix di bawah ditulis untuk evaluasi ini saja.
REVIEWED_EVALUATION = "2026-11-30T08:54:03+00:00"
METRIC_LABELS = {"precision": "Precision", "recall": "Recall", "mAP50": "mAP50", "mAP50_95": "mAP50-95"}


def read_file(path, parser):
    """Kembalikan isi file yang sudah diurai, atau None jika tidak ada / rusak."""
    try:
        return parser(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return None


def show_model_info(metrics):
    st.subheader("Informasi model")
    args = read_file(REPORTS_DIR / "args.yaml", yaml.safe_load) or {}
    a, b, c = st.columns(3)
    ui.stat(a, "🧠", "Model YOLO", metrics.get("model", "-"), "transfer learning dari bobot pretrained")
    ui.stat(b, "🏷️", "Jumlah kelas", len(CLASS_NAMES), "jenis sampah")
    ui.stat(c, "🖼️", "Ukuran input", metrics.get("imgsz", "-"), "imgsz saat evaluasi")
    st.write("**Kelas:** " + ", ".join(f"{n} ({CLASS_ID_LABEL[n]})" for n in CLASS_NAMES))

    versions = metrics.get("versions", {})
    st.caption(f"Ultralytics {versions.get('ultralytics', '-')} · PyTorch {versions.get('torch', '-')} · "
               f"GPU {metrics.get('gpu', '-')}")
    if args:
        keys = ["epochs", "patience", "batch", "imgsz", "optimizer", "degrees", "seed"]
        with st.expander("Konfigurasi training"):
            st.dataframe(pd.DataFrame({"Pengaturan": keys, "Nilai": [str(args.get(k, "-")) for k in keys]}),
                         hide_index=True, width="stretch")
            st.caption("epochs adalah batas yang diatur. Dengan optimizer auto, Ultralytics memilih "
                       "optimizer dan learning rate sendiri.")


def show_dataset(metrics):
    st.subheader("Dataset yang digunakan")
    st.markdown(f"[Garbage Detection – 6 Waste Categories]({DATASET_URL}) (Viswa Prakash, Kaggle), "
                "berasal dari *GARBAGE CLASSIFICATION 3* (Material Identification, Roboflow Universe). "
                "Lisensi yang tercantum: CC BY 4.0.")
    st.caption("Perubahan: validasi label, penghapusan file identik, split ulang berbasis grup, "
               "dan kelas Biodegradable dinamai Organic.")
    report = read_file(REPORTS_DIR / "prepare_report.json", json.loads)
    if not report:
        st.info(f"Gambar test: {metrics.get('test_images', '-')}. Rincian lain muncul jika "
                "models/reports/prepare_report.json tersedia.")
        return
    images = report.get("images_per_split", {})
    for column, (split, label) in zip(st.columns(3), [("train", "Train"), ("val", "Validation"), ("test", "Test")]):
        ui.stat(column, "📂", label, images.get(split, "-"), "gambar")
    objects = report.get("objects_per_split", {})
    if objects:
        st.write("**Jumlah objek (bounding box) per kelas**")
        table = pd.DataFrame(objects).reindex(index=CLASS_NAMES, columns=["train", "val", "test"]).fillna(0)
        st.dataframe(table.astype(int), width="stretch")


def show_metrics(overall, per_class):
    st.subheader("Hasil evaluasi pada data test")
    for column, (key, label) in zip(st.columns(4), METRIC_LABELS.items()):
        ui.stat(column, "📏", label, f"{overall[key]:.3f}")
    with st.expander("Arti metrik"):
        st.markdown("- **Precision:** proporsi kotak prediksi yang benar.\n"
                    "- **Recall:** proporsi objek asli yang berhasil ditemukan.\n"
                    "- **mAP50:** rata-rata AP dengan ambang tumpang tindih kotak (IoU) 0,50.\n"
                    "- **mAP50-95:** rata-rata pada IoU 0,50 sampai 0,95; lebih ketat soal posisi kotak.")
    table = per_class.set_index("class").rename(columns=METRIC_LABELS)
    st.dataframe(table.round(3), width="stretch")
    st.bar_chart(table, stack=False)


def show_plots():
    plots = [
        ("confusion_matrix_normalized.png", "Confusion matrix ternormalisasi (test)",
         "Kolom = kelas asli, baris = prediksi. Tiap kolom dinormalisasi."),
        ("confusion_matrix.png", "Confusion matrix (test)", "Jumlah kotak, bukan proporsi."),
        ("results.png", "Grafik training dan validation",
         "Baris atas memuat loss train, baris bawah loss validation; metrik dihitung pada validation."),
    ]
    for filename, title, caption in plots:
        st.subheader(title)
        if (REPORTS_DIR / filename).is_file():
            st.image(str(REPORTS_DIR / filename), width="stretch")
            st.caption(caption)
        else:
            st.info(f"File models/reports/{filename} belum ada.")


def show_strengths_and_limits(metrics, per_class):
    st.subheader("Kemampuan dan keterbatasan")
    scores = per_class.set_index("class")
    rows = "".join(
        f"<li><b>{label}</b>: tertinggi {scores[key].idxmax()} ({scores[key].max():.3f}), "
        f"terendah {scores[key].idxmin()} ({scores[key].min():.3f})</li>"
        for key, label in METRIC_LABELS.items())
    ui.card("📊 Perbandingan antarkelas", f"<ul>{rows}</ul>")
    ui.card("✅ Kemampuan", "<ul><li>Mendeteksi enam jenis sampah dan menandai lokasinya.</li>"
            "<li>Menampilkan confidence score untuk tiap kotak.</li>"
            "<li>Menyediakan ambang confidence yang bisa diatur.</li></ul>")
    if metrics.get("evaluated_at") == REVIEWED_EVALUATION:
        ui.card("🔎 Temuan dari confusion matrix", "<ul>"
                "<li>Nilai diagonal berkisar 0,70 (Paper) sampai 0,83 (Cardboard).</li>"
                "<li>Organic (0,22) dan Paper (0,20) paling sering tidak terdeteksi (baris background).</li>"
                "<li>Tertukar antarkelas terbesar: Metal diprediksi Plastic (0,08).</li>"
                "<li>Dari kotak palsu pada background, sekitar 55% diberi label Organic.</li></ul>"
                "<p>Ambang dan aturan pencocokan confusion matrix berbeda dari tabel metrik, "
                "sehingga nilai diagonal tidak sama dengan recall di tabel.</p>")
    ui.card("⚠️ Keterbatasan", "<ul><li>Objek bisa terlewat, salah kelas, atau muncul kotak palsu.</li>"
            "<li>Satu benda bisa mendapat lebih dari satu kotak, sehingga jumlah objek terlalu besar.</li>"
            "<li>Benda di luar enam kelas tidak dikenali dengan benar.</li>"
            "<li>Hasil pada data test belum tentu sama pada foto lapangan, video, atau webcam. "
            "Cahaya redup, buram, objek kecil, dan latar ramai perlu diuji.</li>"
            "<li>Jangan memakai hasilnya sebagai satu-satunya dasar pemilahan.</li></ul>")


def render():
    ui.page_title("Model Insight", "Informasi model, dataset, dan hasil evaluasi.")
    if not METRICS_PATH.is_file():
        st.info("Belum ada hasil evaluasi. Angka akan muncul setelah models/metrics.json dari notebook "
                "ditambahkan. Aplikasi tidak menampilkan angka perkiraan.")
        return
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        overall = {key: float(metrics["overall"][key]) for key in METRIC_LABELS}
        per_class = pd.DataFrame(metrics["per_class"])[["class", *METRIC_LABELS]]
        if per_class.empty:
            raise ValueError("per_class kosong")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"metrics.json tidak valid: {exc}")
        return
    show_model_info(metrics)
    show_dataset(metrics)
    show_metrics(overall, per_class)
    show_plots()
    show_strengths_and_limits(metrics, per_class)
