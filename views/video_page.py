import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from wastevision import stats, ui
from wastevision.config import MAX_VIDEO_MB, MAX_VIDEO_SECONDS, size_error
from wastevision.video import process_video


def show_summary(report):
    """Ringkasan: angka objek adalah penjumlahan nilai puncak tiap kelas, bukan objek unik."""
    first, second, third = st.columns(3)
    first.metric("Total puncak per kelas", sum(report["peak"].values()),
                 help="Jumlah kotak terbanyak tiap kelas dalam satu frame, lalu dijumlahkan.")
    second.metric("Jenis kelas terdeteksi", len(report["peak"]))
    third.metric("Frame diproses", report["frames"])
    st.caption("Ini bukan jumlah benda unik karena aplikasi tidak melacak objek antar-frame. "
               "Nilai puncak tiap kelas bisa berasal dari frame berbeda, dan deteksi yang salah ikut terhitung. "
               "Angka total yang sama dicatat di Dashboard.")


def render():
    ui.page_title("Video Detection", f"MP4, MOV, atau AVI, maksimal {MAX_VIDEO_MB} MB. "
                  f"Hanya {MAX_VIDEO_SECONDS} detik pertama yang diproses.")
    detector = ui.require_detector()
    upload = st.file_uploader("Pilih video", type=["mp4", "mov", "avi"])
    if upload is None:
        return
    problem = size_error(upload.size, MAX_VIDEO_MB)
    if problem:
        st.error(problem)
        return
    data = upload.getvalue()
    conf, iou = ui.threshold_controls("vid")
    stride = st.select_slider("Proses setiap N frame", [1, 2, 3, 5], value=2,
                              help="Nilai lebih besar lebih cepat, tetapi gerakan terlihat kurang halus.")
    key = (hashlib.sha256(data).hexdigest(), conf, iou, stride)
    if st.button("▶ Proses Video", type="primary"):
        bar = st.progress(0.0, "Memproses video...")
        try:
            with tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / f"input{Path(upload.name).suffix.lower()}"
                target = Path(folder) / "output.mp4"
                source.write_bytes(data)
                report = process_video(str(source), str(target), detector, conf, iou, stride,
                                       progress=lambda p: bar.progress(p, f"Memproses video... {p:.0%}"))
                st.session_state.video_result = (key, target.read_bytes(), report)
        except Exception as exc:
            st.error(f"Video gagal diproses: {exc}")
            return
        finally:
            bar.empty()
        stats.record("video", report["peak"], ui.session_id())

    result = st.session_state.get("video_result")
    if not result or result[0] != key:
        return
    _, video, report = result
    st.video(video)
    if report["truncated"]:
        st.warning(f"Video dipotong pada {MAX_VIDEO_SECONDS} detik pertama.")
    show_summary(report)
    if report["peak"]:
        st.dataframe(pd.DataFrame({
            "Kelas": list(report["peak"]),
            "Maks. objek dalam satu frame": list(report["peak"].values()),
            "Jumlah frame yang memuat kelas": [report["frame_hits"][n] for n in report["peak"]],
        }), hide_index=True, width="stretch")
    else:
        st.info("Tidak ada objek terdeteksi di atas ambang confidence.")
    st.download_button("Unduh video hasil", video, "hasil_deteksi.mp4", "video/mp4")
