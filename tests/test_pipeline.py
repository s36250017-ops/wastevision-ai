"""Uji pipeline dataset dengan data sintetis (bukan data sampah asli)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
import dataset_utils as du  # noqa: E402
import eda  # noqa: E402
import prepare_dataset as pp  # noqa: E402


def noise(seed):
    small = np.random.default_rng(seed).integers(0, 255, (12, 12, 3), np.uint8)
    return cv2.resize(small, (128, 128), interpolation=cv2.INTER_CUBIC)


def add(root, split, name, img, label):
    for sub in ("images", "labels"):
        (root / split / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / split / "images" / f"{name}.png"), img)
    if label is not None:
        (root / split / "labels" / f"{name}.txt").write_text(label)


@pytest.fixture
def raw(tmp_path):
    root = tmp_path / "raw"
    seed = 0
    # Meniru split bawaan yang terpisah per kelas.
    for split, classes in [("train", range(6)), ("valid", [0, 1, 2]), ("test", [3, 4, 5])]:
        for c in classes:
            for i in range(20):
                seed += 1
                add(root, split, f"{split}_{c}_{i}", noise(seed), f"{c} 0.5 0.5 0.4 0.4\n")
    base = noise(9001)
    add(root, "train", "foto_jpg.rf." + "a" * 32, base, "1 0.5 0.5 0.2 0.2\n")
    add(root, "test", "salinan_flip", np.fliplr(base).copy(), "1 0.5 0.5 0.2 0.2\n")
    add(root, "valid", "salinan_identik", base, "1 0.5 0.5 0.2 0.2\n")
    add(root, "train", "poligon", noise(9002), "2 0.1 0.1 0.5 0.1 0.5 0.6\n")
    add(root, "train", "rusak", noise(9003), "9 0.5 0.5 0.1 0.1\n")
    add(root, "train", "kosong", noise(9004), "")
    add(root, "train", "tanpa_label", noise(9005), None)
    (root / "data.yaml").write_text(yaml.safe_dump({"names": [n.upper() for n in du.SOURCE_NAMES]}))
    return root


def test_parse_lines():
    box, note = du.parse_label_line("2 0.1 0.1 0.5 0.1 0.5 0.6")
    assert note == "poligon_ke_bbox"
    assert box == pytest.approx((2, 0.3, 0.35, 0.4, 0.5))
    for bad in ["9 .5 .5 .1 .1", "1.5 .5 .5 .1 .1", "1 .5 .5 0 .1", "1 2 .5 .1 .1", "1 a b c d", "1 .5 .5"]:
        with pytest.raises(ValueError):
            du.parse_label_line(bad)


def test_wrong_class_order_is_rejected(raw):
    (raw / "data.yaml").write_text(yaml.safe_dump({"names": list(reversed(du.SOURCE_NAMES))}))
    with pytest.raises(ValueError):
        du.check_source_names(raw)


def test_end_to_end(raw, tmp_path):
    du.check_source_names(raw)
    records = du.scan(du.find_root(raw), progress=False)
    table = eda.run(records, tmp_path / "eda")
    assert table.loc["paper", "val"] == 0
    assert (tmp_path / "eda" / "audit_biodegradable.png").exists()
    out = tmp_path / "clean"
    report = pp.prepare(records, out)
    assert report["excluded"] == 3
    assert report["exact_duplicates_removed"] == 1
    assert report["safe_fixes"] == {"poligon_ke_bbox": 1}
    assert all(len(report["objects_per_split"][s]) == 6 for s in ("train", "val", "test"))
    import pandas as pd
    manifest = pd.read_csv(out / "split_manifest.csv")
    assert manifest.groupby("group")["split"].nunique().max() == 1
    pair = manifest[manifest.source_file.str.contains("salinan_flip|foto_jpg|salinan_identik")]
    assert pair["group"].nunique() == 1
    shares = manifest["split"].value_counts(normalize=True)
    assert 0.62 < shares["train"] < 0.78
    assert list(yaml.safe_load((out / "data.yaml").read_text())["names"].values()) == du.FINAL_NAMES
    with pytest.raises(FileExistsError):
        pp.prepare(records, out)
