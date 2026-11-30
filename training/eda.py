"""TAHAP 2 - Exploratory Data Analysis.

Contoh:  python eda.py --data /content/raw --out /content/reports/eda
"""
from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dataset_utils import SOURCE_NAMES, check_source_names, find_root, scan

SPLITS = ["train", "val", "test"]


def tables(records):
    images = pd.DataFrame([{
        "split": r.split, "file": r.image.name, "width": r.width, "height": r.height,
        "blur": r.blur, "brightness": r.brightness, "boxes": len(r.boxes),
        "errors": "; ".join(r.errors), "notes": "; ".join(r.notes), "md5": r.md5,
    } for r in records])
    boxes = pd.DataFrame(
        [{"split": r.split, "file": r.image.name, "class": SOURCE_NAMES[b[0]],
          "w": b[3], "h": b[4], "area": b[3] * b[4]} for r in records for b in r.boxes],
        columns=["split", "file", "class", "w", "h", "area"],
    )
    return images, boxes


def class_table(boxes):
    table = pd.crosstab(boxes["class"], boxes["split"])
    return table.reindex(index=SOURCE_NAMES, columns=SPLITS, fill_value=0)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def draw_boxes(record):
    img = cv2.imread(str(record.image))
    h, w = img.shape[:2]
    for cls, cx, cy, bw, bh in record.boxes:
        p1 = (int((cx - bw / 2) * w), int((cy - bh / 2) * h))
        p2 = (int((cx + bw / 2) * w), int((cy + bh / 2) * h))
        cv2.rectangle(img, p1, p2, (0, 200, 90), 2)
        cv2.putText(img, SOURCE_NAMES[cls], (p1[0], max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 90), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def grid(images, titles, path, cols=4):
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, im, title in zip(axes.flat, images, titles):
        ax.imshow(im)
        ax.set_title(title, fontsize=8)
    save(fig, path)


def class_crops(records, class_id, n, seed):
    """Potongan objek satu kelas, dipakai untuk audit definisi kelas."""
    pool = [(r, b) for r in records for b in r.boxes if b[0] == class_id]
    random.Random(seed).shuffle(pool)
    crops, titles = [], []
    for r, (_, cx, cy, bw, bh) in pool:
        img = cv2.imread(str(r.image))
        if img is None:
            continue
        h, w = img.shape[:2]
        crop = img[int((cy - bh / 2) * h):int((cy + bh / 2) * h),
                   int((cx - bw / 2) * w):int((cx + bw / 2) * w)]
        if min(crop.shape[:2], default=0) < 24:
            continue
        crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        titles.append(r.image.name[:24])
        if len(crops) == n:
            break
    return crops, titles


def run(records, out: Path, seed: int = 42):
    out.mkdir(parents=True, exist_ok=True)
    images, boxes = tables(records)
    images.to_csv(out / "images.csv", index=False)
    boxes.to_csv(out / "boxes.csv", index=False)

    counts = images["split"].value_counts().reindex(SPLITS, fill_value=0)
    per_class = class_table(boxes)
    per_class.to_csv(out / "class_distribution.csv")
    print("\n=== Jumlah gambar per subset ===\n", counts.to_string())
    print("\n=== Jumlah objek per kelas per subset ===\n", per_class.to_string())

    missing = [(c, s) for c in per_class.index for s in per_class.columns if per_class.loc[c, s] == 0]
    if missing:
        print("\nPERINGATAN: kelas yang TIDAK ADA pada subset berikut:", missing)
        print("Split bawaan tidak layak dipakai; jalankan prepare_dataset.py.")
    totals = per_class.sum(axis=1)
    if (totals > 0).all():
        print(f"\nRasio ketidakseimbangan (maks/min): {totals.max() / totals.min():.1f}x")

    issues = Counter()
    for r in records:
        issues.update(e.split(": ", 1)[-1] for e in r.errors)
        issues.update(r.notes)
    print("\n=== Masalah anotasi / gambar ===\n", dict(issues) or "tidak ditemukan")
    images[images["errors"] != ""].to_csv(out / "problem_files.csv", index=False)

    dup = images[images.duplicated("md5", keep=False)]
    cross = dup.groupby("md5")["split"].nunique().gt(1).sum() if len(dup) else 0
    print(f"\nFile identik: {len(dup)} | grup identik lintas subset: {cross}")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    per_class.plot.bar(ax=ax)
    ax.set_title("Jumlah objek per kelas dan subset")
    ax.set_ylabel("Jumlah bounding box")
    save(fig, out / "class_distribution.png")

    valid = images[images["width"] > 0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes[0, 0].hist(valid["blur"].clip(upper=valid["blur"].quantile(0.99)), bins=50)
    axes[0, 0].set_title("Ketajaman (varians Laplacian)")
    axes[0, 1].hist(valid["brightness"], bins=50)
    axes[0, 1].set_title("Kecerahan rata-rata")
    axes[1, 0].hist(boxes["area"], bins=50)
    axes[1, 0].set_title("Luas kotak relatif terhadap gambar")
    axes[1, 1].hist(valid["boxes"].clip(upper=40), bins=40)
    axes[1, 1].set_title("Jumlah objek per gambar (dipotong di 40)")
    save(fig, out / "quality_and_boxes.png")
    sizes = Counter(zip(valid["width"], valid["height"]))
    print("\nUkuran gambar paling umum:", sizes.most_common(5))
    print(f"Kotak sangat kecil (<0,5% luas gambar): {(boxes['area'] < 0.005).sum()}")
    valid.nsmallest(30, "blur")[["split", "file", "blur"]].to_csv(out / "blurriest.csv", index=False)

    usable = [r for r in records if r.boxes and r.width]
    sample = random.Random(seed).sample(usable, min(12, len(usable)))
    grid([draw_boxes(r) for r in sample], [f"{r.split}: {r.image.name[:22]}" for r in sample],
         out / "samples_with_boxes.png")
    for class_id, name in enumerate(SOURCE_NAMES):
        crops, titles = class_crops(records, class_id, 40, seed)
        grid(crops, titles, out / f"audit_{name}.png", cols=8)
    print(f"\nLaporan disimpan di: {out}")
    return per_class


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path("reports/eda"), type=Path)
    args = ap.parse_args()
    root = find_root(args.data)
    check_source_names(root)
    run(scan(root), args.out)
