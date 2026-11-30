"""Fungsi bersama untuk membaca, memvalidasi, dan memindai dataset format YOLO."""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

# Urutan ID mengikuti dataset sumber. JANGAN diubah tanpa melatih ulang model.
SOURCE_NAMES = ["biodegradable", "cardboard", "glass", "metal", "paper", "plastic"]
FINAL_NAMES = ["Organic", "Cardboard", "Glass", "Metal", "Paper", "Plastic"]
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TOL = 1e-3  # toleransi pembulatan koordinat


@dataclass
class Record:
    split: str
    image: Path
    label: Path
    boxes: list = field(default_factory=list)   # (cls, cx, cy, w, h)
    errors: list = field(default_factory=list)  # membuat gambar dikeluarkan
    notes: list = field(default_factory=list)   # perbaikan aman yang dicatat
    width: int = 0
    height: int = 0
    blur: float = 0.0
    brightness: float = 0.0
    md5: str = ""
    hashes: tuple = ()  # dHash dari 8 orientasi

    @property
    def usable(self) -> bool:
        return not self.errors and bool(self.boxes)


def find_root(base: Path) -> Path:
    """Cari folder yang berisi train/images (nama folder pembungkus bisa berbeda)."""
    base = Path(base)
    candidates = sorted(
        (p.parent.parent for p in base.rglob("images") if p.parent.name == "train"),
        key=lambda p: len(p.parts),
    )
    if not candidates:
        raise FileNotFoundError(f"Folder train/images tidak ditemukan di {base}")
    return candidates[0]


def check_source_names(root: Path) -> list[str]:
    """Pastikan urutan kelas dataset sama dengan yang diharapkan. Berhenti jika beda."""
    files = sorted(root.rglob("data.yaml")) or sorted(root.parent.rglob("data.yaml"))
    if not files:
        raise FileNotFoundError("data.yaml tidak ditemukan; urutan class ID tidak bisa diverifikasi.")
    names = yaml.safe_load(files[0].read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    got = [str(n).strip().lower() for n in names]
    if got != SOURCE_NAMES:
        raise ValueError(f"Urutan kelas berbeda.\n  Diharapkan: {SOURCE_NAMES}\n  Ditemukan : {got}")
    return got


def parse_label_line(line: str, n_classes: int = 6):
    """Kembalikan (box, catatan). Lempar ValueError jika baris tidak valid.

    - 5 kolom  : bounding box YOLO biasa.
    - >=7 kolom ganjil : poligon, diubah menjadi kotak pembungkus yang persis.
    """
    parts = line.split()
    try:
        values = [float(v) for v in parts]
    except ValueError as exc:
        raise ValueError("ada nilai bukan angka") from exc
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("baris kosong / nilai tak hingga")
    if values[0] != int(values[0]) or not 0 <= int(values[0]) < n_classes:
        raise ValueError(f"class ID tidak valid: {parts[0]}")
    cls, coords = int(values[0]), values[1:]
    note = None
    if any(c < -TOL or c > 1 + TOL for c in coords):
        raise ValueError("koordinat di luar rentang 0..1")
    if len(coords) == 4:
        cx, cy, w, h = coords
        if w <= 0 or h <= 0:
            raise ValueError("lebar/tinggi kotak <= 0")
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[0::2], coords[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        note = "poligon_ke_bbox"
    else:
        raise ValueError(f"jumlah kolom tidak dikenali: {len(parts)}")
    if min(x1, y1) < -TOL or max(x2, y2) > 1 + TOL:
        note = "kotak_dipotong_ke_tepi_gambar"
    x1, y1 = max(x1, 0.0), max(y1, 0.0)
    x2, y2 = min(x2, 1.0), min(y2, 1.0)
    if x2 - x1 <= 1e-6 or y2 - y1 <= 1e-6:
        raise ValueError("luas kotak nol")
    return (cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), note


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def orientation_hashes(gray: np.ndarray) -> tuple:
    """Hash untuk 4 rotasi x (asli, flip) agar salinan augmentasi ikut terdeteksi."""
    out = []
    for base in (gray, np.fliplr(gray)):
        for k in range(4):
            out.append(dhash(np.ascontiguousarray(np.rot90(base, k))))
    return tuple(out)


_RF = re.compile(r"^(?P<stem>.+?)[._-](?:jpe?g|png|bmp|webp)\.rf\.[0-9a-fA-F]+$", re.I)


def source_key(path: Path) -> str | None:
    """Nama gambar asli pada ekspor Roboflow: <asli>_jpg.rf.<hash>.jpg."""
    match = _RF.match(path.stem)
    return match.group("stem").lower() if match else None


def inspect(split: str, image_path: Path, label_path: Path) -> Record:
    rec = Record(split, image_path, label_path)
    raw = image_path.read_bytes()
    rec.md5 = hashlib.md5(raw).hexdigest()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        rec.errors.append("gambar_rusak")
        return rec
    rec.height, rec.width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rec.blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    rec.brightness = float(gray.mean())
    rec.hashes = orientation_hashes(gray)

    if not label_path.exists():
        rec.errors.append("label_hilang")
        return rec
    seen = set()
    lines = [l.strip() for l in label_path.read_text(encoding="utf-8", errors="replace").splitlines()]
    for number, line in enumerate((l for l in lines if l), start=1):
        try:
            box, note = parse_label_line(line)
        except ValueError as exc:
            rec.errors.append(f"baris {number}: {exc}")
            continue
        key = (box[0],) + tuple(round(v, 5) for v in box[1:])
        if key in seen:
            rec.notes.append("kotak_duplikat_dihapus")
            continue
        seen.add(key)
        rec.boxes.append(box)
        if note:
            rec.notes.append(note)
    if not rec.boxes and not rec.errors:
        rec.errors.append("label_kosong")
    return rec


def scan(root: Path, progress: bool = True) -> list[Record]:
    records = []
    for split, folder in SPLIT_DIRS.items():
        img_dir = root / folder / "images"
        if not img_dir.exists():
            print(f"PERINGATAN: {img_dir} tidak ada")
            continue
        files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
        for i, path in enumerate(files, 1):
            records.append(inspect(split, path, root / folder / "labels" / f"{path.stem}.txt"))
            if progress and (i % 1000 == 0 or i == len(files)):
                print(f"  {split}: {i}/{len(files)}")
    if not records:
        raise RuntimeError("Tidak ada gambar yang ditemukan.")
    return records
