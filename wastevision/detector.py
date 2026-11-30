"""Pembungkus model YOLO. Menolak model yang kelasnya tidak sesuai proyek."""
import threading
from pathlib import Path

from .config import CLASS_NAMES, IMAGE_SIZE
from .drawing import Detection


class ModelError(RuntimeError):
    pass


def validate_names(names) -> None:
    ordered = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    if ordered != CLASS_NAMES:
        raise ModelError(
            f"Kelas model tidak sesuai. Diharapkan {CLASS_NAMES}, ditemukan {ordered[:10]}. "
            "Gunakan best.pt hasil notebook training WasteVision."
        )


class Detector:
    def __init__(self, path: Path):
        if not Path(path).is_file():
            raise ModelError("File models/best.pt belum ada.")
        from ultralytics import YOLO  # impor lambat agar halaman lain tetap ringan

        self.model = YOLO(str(path))
        validate_names(self.model.names)
        # Predictor Ultralytics tidak aman dipakai banyak thread sekaligus.
        self._lock = threading.Lock()

    def predict(self, image_bgr, conf: float, iou: float, imgsz: int = IMAGE_SIZE) -> list:
        with self._lock:
            result = self.model.predict(image_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
        boxes = result.boxes
        return [
            Detection(int(c), CLASS_NAMES[int(c)], float(s), tuple(float(v) for v in xyxy))
            for xyxy, s, c in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist())
        ]
