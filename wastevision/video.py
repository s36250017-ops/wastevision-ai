"""Memproses video frame demi frame dan menghasilkan MP4 H.264 yang bisa diputar browser."""
from collections import Counter
from fractions import Fraction

import cv2

from .config import CLASS_NAMES, MAX_VIDEO_SECONDS
from .drawing import count_by_class, draw


def process_video(src: str, dst: str, detector, conf: float, iou: float, stride: int = 2,
                  max_side: int = 960, progress=None) -> dict:
    import av

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError("Video tidak dapat dibaca.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    limit = int(fps * MAX_VIDEO_SECONDS)
    expected = min(total, limit) if total else limit
    peak, frame_hits = Counter(), Counter()
    out = stream = None
    index = processed = 0
    try:
        while index < limit:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if (index - 1) % stride:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, max_side / max(height, width))
            size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
            frame = cv2.resize(frame, size)
            detections = detector.predict(frame, conf, iou)
            counts = count_by_class(detections)
            for name, n in counts.items():
                peak[name] = max(peak[name], n)
                frame_hits[name] += 1
            if out is None:
                out = av.open(dst, "w")
                rate = Fraction(fps / stride).limit_denominator(1000)
                stream = out.add_stream("libx264", rate=rate)
                stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
            video_frame = av.VideoFrame.from_ndarray(draw(frame, detections), format="bgr24")
            for packet in stream.encode(video_frame):
                out.mux(packet)
            processed += 1
            if progress:
                progress(min(index / expected, 1.0))
        if out is None:
            raise ValueError("Tidak ada frame yang terbaca dari video.")
        for packet in stream.encode():
            out.mux(packet)
    finally:
        cap.release()
        if out is not None:
            out.close()
    return {
        "frames": processed,
        "peak": {n: peak[n] for n in CLASS_NAMES if peak[n]},
        "frame_hits": {n: frame_hits[n] for n in CLASS_NAMES if frame_hits[n]},
        "truncated": total > limit,
    }
