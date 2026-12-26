"""Smoke + correctness tests for the YOLO wrapper.

Uses the sample image bundled with the `ultralytics` package itself (a bus
with pedestrians) so the test needs no network access beyond what pip
install already required, and no webcam/display.
"""

from pathlib import Path

import cv2

import numpy as np

from web.backend import detector
from web.backend.detector import detect


def _bundled_sample() -> Path:
    import ultralytics
    path = Path(ultralytics.__file__).resolve().parent / "assets" / "bus.jpg"
    assert path.exists(), f"expected sample image at {path}"
    return path


def test_detects_known_classes_in_sample_image():
    image = cv2.imread(str(_bundled_sample()))
    detections = detect(image, conf=0.35)

    labels = {d["label"] for d in detections}
    assert "bus" in labels
    assert "person" in labels
    assert all(0.0 <= d["confidence"] <= 1.0 for d in detections)
    assert all(len(d["box"]) == 4 for d in detections)


def test_blank_image_yields_no_detections():
    import numpy as np
    blank = np.zeros((480, 640, 3), dtype="uint8")
    assert detect(blank, conf=0.35) == []


def test_load_image_reads_chinese_paths_and_applies_phone_rotation(tmp_path):
    from PIL import Image
    path = tmp_path / "我的照片.jpg"
    exif = Image.Exif()
    exif[274] = 6                              # "rotate 90 degrees", what phones write for portrait shots
    Image.new("RGB", (40, 20), "red").save(path, exif=exif)
    image = detector.load_image(path)
    assert image.shape == (40, 20, 3)
    assert detector.load_image(path.read_bytes()).shape == image.shape


def test_load_image_returns_none_for_unreadable_files(tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"not an image")
    for source in (tmp_path / "x.jpg", tmp_path / "missing.jpg", tmp_path, b""):
        assert detector.load_image(source) is None


def test_photo_detection_falls_back_when_the_larger_model_is_unavailable(monkeypatch):
    used = []

    def fake(image, conf, weights=detector.MODEL_NAME):
        used.append(weights)
        if weights == detector.PHOTO_MODEL:
            raise ConnectionError("offline")
        return ["ok"]
    monkeypatch.setattr(detector, "detect", fake)
    assert detector.detect_photo(np.zeros((8, 8, 3), np.uint8)) == ["ok"]
    assert used == [detector.PHOTO_MODEL, detector.MODEL_NAME]
