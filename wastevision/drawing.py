"""Menggambar bounding box dan merangkum hasil deteksi (tanpa ketergantungan pada model)."""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .config import CLASS_COLORS, CLASS_ID_LABEL


@dataclass(frozen=True)
class Detection:
    class_id: int
    name: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 dalam piksel


def hex_to_bgr(value: str) -> tuple:
    value = value.lstrip("#")
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def draw(image_bgr: np.ndarray, detections) -> np.ndarray:
    out = image_bgr.copy()
    height, width = out.shape[:2]
    thick = max(2, round(max(height, width) / 450))
    scale = max(0.5, max(height, width) / 1400)
    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.box)
        color = hex_to_bgr(CLASS_COLORS.get(det.name, "#FFFFFF"))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{det.name} {det.confidence:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick // 2))
        left = max(0, min(x1, width - tw - 6))
        top = y1 - th - base - 6
        if top < 0:
            top = max(0, y1)
        cv2.rectangle(out, (left, top), (left + tw + 6, top + th + base + 6), color, -1)
        cv2.putText(out, text, (left + 3, top + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), max(1, thick // 2), cv2.LINE_AA)
    return out


def count_by_class(detections) -> dict:
    return dict(Counter(d.name for d in detections))


def to_table(detections) -> pd.DataFrame:
    rows = [{
        "No": i, "Kelas": d.name, "Kategori": CLASS_ID_LABEL.get(d.name, d.name),
        "Confidence (%)": round(d.confidence * 100, 1),
        "x1": round(d.box[0]), "y1": round(d.box[1]), "x2": round(d.box[2]), "y2": round(d.box[3]),
    } for i, d in enumerate(sorted(detections, key=lambda d: -d.confidence), 1)]
    return pd.DataFrame(rows, columns=["No", "Kelas", "Kategori", "Confidence (%)", "x1", "y1", "x2", "y2"])
