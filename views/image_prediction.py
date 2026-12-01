import hashlib
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from wastevision import stats, ui
from wastevision.config import MAX_IMAGE_MB, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, size_error
from wastevision.drawing import count_by_class, draw, to_table
from wastevision.waste_guide import render_waste_guide  # panduan pemilahan


def load_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    # Diperiksa dari header, sebelum seluruh piksel dimuat ke memori.
    if image.format not in ("JPEG", "PNG", "MPO"):  # MPO: sebagian foto JPEG dari HP
        raise ValueError("Isi file bukan JPG atau PNG.")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(f"Resolusi gambar terlalu besar (maksimal {MAX_IMAGE_PIXELS // 1_000_000} megapiksel).")
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return image


def composition_table(counts: dict) -> pd.DataFrame:
    """Persentase tiap kelas dari jumlah kotak yang terdeteksi (urut dari terbesar)."""
    total = sum(counts.values())
    rows = [{"Kelas": name, "Jumlah": number, "Persentase": number / total * 100}
            for name, number in counts.items()]
    return pd.DataFrame(rows).sort_values("Persentase", ascending=False).reset_index(drop=True)


def render_composition(counts: dict) -> None:
    """Ringkasan komposisi di bawah gambar (tidak ditulis pada gambar)."""
    comp = composition_table(counts)
    top = comp[comp["Persentase"] == comp["Persentase"].max()]
    names = " dan ".join(top["Kelas"])
    st.subheader("📊 Komposisi sampah terdeteksi")
    st.write(f"Kategori dominan: **{names}** ({top['Persentase'].iloc[0]:.1f}% dari objek terdeteksi)")
    st.dataframe(
        comp, hide_index=True, width="stretch",
        column_config={"Persentase": st.column_config.ProgressColumn(
            "Persentase", format="%.1f%%", min_value=0, max_value=100)})
    st.caption("Persentase dihitung dari jumlah kotak yang terdeteksi, bukan dari ukuran atau berat sampah. "
               "Objek yang tidak terdeteksi model tidak ikut terhitung, dan satu benda bisa mendapat lebih dari satu kotak.")


def render():
    ui.page_title("Image Prediction", f"Unggah foto JPG, JPEG, atau PNG, maksimal {MAX_IMAGE_MB} MB. "
                  "Gambar tidak disimpan oleh aplikasi.")
    detector = ui.require_detector()
    upload = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png"])
    if upload is None:
        return
    problem = size_error(upload.size, MAX_IMAGE_MB)
    if problem:
        st.error(problem)
        return
    data = upload.getvalue()
    try:
        image = load_image(data)
    except ValueError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("File tidak dapat dibaca sebagai gambar. File mungkin rusak.")
        return
    conf, iou = ui.threshold_controls("img")
    key = (hashlib.sha256(data).hexdigest(), conf, iou)
    left, right = st.columns(2)
    left.subheader("Preview")
    left.image(image, width="stretch")

    if st.button("🔍 Mulai Deteksi", type="primary"):
        with st.spinner("Mendeteksi..."):
            bgr = np.asarray(image)[:, :, ::-1].copy()
            detections = detector.predict(bgr, conf, iou)
        st.session_state.image_result = (key, detections, draw(bgr, detections)[:, :, ::-1])
        stats.record("image", count_by_class(detections), ui.session_id())

    result = st.session_state.get("image_result")
    if not result or result[0] != key:
        return
    _, detections, annotated = result
    right.subheader("Hasil deteksi")
    right.image(annotated, width="stretch")
    st.metric("Jumlah objek ditemukan", len(detections))
    if not detections:
        st.info("Tidak ada objek di atas ambang confidence. Ini tidak berarti gambar bebas sampah. "
                "Coba turunkan ambang atau gunakan foto yang lebih jelas.")
    else:
        counts = count_by_class(detections)
        for column, (name, number) in zip(st.columns(len(counts)), counts.items()):
            column.metric(name, number)
        table = to_table(detections)
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Unduh tabel (CSV)", table.to_csv(index=False).encode(), "prediksi.csv", "text/csv")
        render_composition(counts)         # BARU: komposisi persen per kelas
        render_waste_guide(counts.keys())  # panduan pemilahan
    buffer = io.BytesIO()
    Image.fromarray(annotated).save(buffer, "PNG")
    st.download_button("Unduh gambar hasil (PNG)", buffer.getvalue(), "hasil_deteksi.png", "image/png")