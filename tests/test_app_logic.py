import numpy as np
import pytest

from wastevision import stats
from wastevision.config import CLASS_NAMES
from wastevision.detector import Detector, ModelError, validate_names
from wastevision.drawing import Detection, count_by_class, draw, to_table


def test_class_mapping_matches_training():
    from training.dataset_utils import FINAL_NAMES
    assert CLASS_NAMES == FINAL_NAMES


def test_wrong_model_is_rejected():
    validate_names(dict(enumerate(CLASS_NAMES)))
    with pytest.raises(ModelError):
        validate_names({0: "person", 1: "bicycle"})
    with pytest.raises(ModelError):
        validate_names(list(reversed(CLASS_NAMES)))


def test_missing_model(tmp_path):
    with pytest.raises(ModelError):
        Detector(tmp_path / "best.pt")


def test_draw_and_table():
    image = np.zeros((200, 300, 3), np.uint8)
    found = [Detection(5, "Plastic", 0.5, (10, 10, 100, 100)), Detection(2, "Glass", 0.9, (250, 0, 299, 80))]
    out = draw(image, found)
    assert out.any() and not image.any()
    assert count_by_class(found) == {"Plastic": 1, "Glass": 1}
    assert to_table(found)["Kelas"].tolist() == ["Glass", "Plastic"]
    assert to_table([]).empty


def test_stats_roundtrip(tmp_path):
    db = tmp_path / "s.db"
    assert stats.summary(stats.load(path=db))["objects"] == 0
    stats.record("image", {"Plastic": 2, "Metal": 1}, "a", db)
    stats.record("image", {}, "a", db)
    stats.record("video", {"Glass": 4}, "b", db)
    everything = stats.summary(stats.load(path=db))
    assert (everything["images"], everything["videos"], everything["objects"]) == (2, 1, 7)
    assert stats.summary(stats.load("a", db))["per_class"]["Plastic"] == 2
    assert str(stats.load(path=db)["ts"].dt.tz) == "Asia/Jakarta"
    with pytest.raises(ValueError):
        stats.record("image", {"Dog": 1}, "a", db)
