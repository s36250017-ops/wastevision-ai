import os
import threading

import streamlit as st

from wastevision import stats, ui
from wastevision.drawing import count_by_class, draw, to_table


def _secret(name):
    try:
        return st.secrets.get(name)
    except Exception:  # tidak ada file secrets
        return None


def rtc_configuration():
    """Kembalikan (konfigurasi, punya_turn)."""
    # 1) Cloudflare: streamlit-webrtc >= 0.78 mengambil kredensial sendiri dari environment.
    keys = ["CLOUDFLARE_TURN_KEY_ID", "CLOUDFLARE_TURN_KEY_API_TOKEN"]
    for key in keys:
        if _secret(key):
            os.environ[key] = str(_secret(key))
    if all(os.environ.get(k) for k in keys):
        return None, True
    stun = {"urls": ["stun:stun.l.google.com:19302"]}
    # 2) TURN lain dengan kredensial statis, dari bagian [turn] pada secrets.
    turn = _secret("turn")
    if turn:
        server = {"urls": list(turn["urls"]), "username": turn["username"], "credential": turn["credential"]}
        return {"iceServers": [stun, server]}, True
    # 3) STUN saja: cukup untuk localhost, sering gagal di cloud.
    return {"iceServers": [stun]}, False


class WasteProcessor:
    def __init__(self, detector):
        self.detector = detector
        self.conf, self.iou = 0.35, 0.5
        self._lock = threading.Lock()
        self._latest = None  # (frame_anotasi_bgr, daftar_deteksi)
        self.error = None

    def recv(self, frame):
        import av

        image = frame.to_ndarray(format="bgr24")
        try:
            detections = self.detector.predict(image, self.conf, self.iou)
            annotated = draw(image, detections)
            with self._lock:
                self._latest, self.error = (annotated, detections), None
        except Exception as exc:  # tampilkan di UI, jangan putuskan stream
            annotated, self.error = image, str(exc)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def latest(self):
        with self._lock:
            return self._latest


def render():
    ui.page_title("Real-Time Detection", "Video diproses di server dan tidak disimpan.")
    detector = ui.require_detector()
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.error("Paket streamlit-webrtc belum terpasang (lihat requirements.txt).")
        return
    conf, iou = ui.threshold_controls("cam")
    config, has_turn = rtc_configuration()
    if not has_turn:
        st.info("Server TURN belum dikonfigurasi. Kamera biasanya berjalan di localhost, tetapi bisa gagal "
                "tersambung pada versi online. Lihat docs/DEPLOYMENT.md.")
    st.write("Tekan **Mulai Deteksi**, lalu pilih **Izinkan** saat browser meminta akses kamera.")
    options = {} if config is None else {"rtc_configuration": config}
    context = webrtc_streamer(
        key="wastevision-camera", mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: WasteProcessor(detector),
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
        async_processing=True,
        translations={"start": "▶ Mulai Deteksi", "stop": "⏹ Hentikan", "select_device": "Pilih kamera"},
        **options)
    if context.video_processor:
        context.video_processor.conf, context.video_processor.iou = conf, iou

    @st.fragment(run_every=1.0 if context.state.playing else None)
    def live_panel():
        processor = context.video_processor
        if not context.state.playing or processor is None:
            return
        if processor.error:
            st.error(f"Inferensi gagal: {processor.error}")
        latest = processor.latest()
        if latest is None:
            st.caption("Menunggu frame pertama...")
            return
        _, detections = latest
        st.metric("Objek pada frame terakhir", len(detections))
        st.dataframe(to_table(detections), hide_index=True, width="stretch")
        if st.button("💾 Simpan snapshot ke Dashboard"):
            stats.record("camera", count_by_class(detections), ui.session_id())
            st.success(f"Snapshot dicatat ({len(detections)} objek).")

    live_panel()
    st.caption("Kecepatan bergantung pada CPU server dan jaringan. Hosting gratis tanpa GPU dapat terasa lambat.")
