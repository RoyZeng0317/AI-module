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
    monkeypatch.setattr(detector, "whole_photo", lambda *_: [])
    monkeypatch.setattr(detector, "merge", lambda found, more: found)
    assert detector.detect_photo(np.zeros((8, 8, 3), np.uint8), conf=0.3) == ["ok"]
    assert used == [detector.PHOTO_MODEL, detector.MODEL_NAME, detector.WIDE_MODEL]


def _seen(label, confidence, box):
    return {"label": label, "name": detector.NAMES.get(label, label), "confidence": confidence, "box": box}


def test_photo_detection_survives_when_the_extra_models_are_unavailable(monkeypatch):
    cat = _seen("cat", .9, [0, 0, 50, 50])

    def fake(image, conf, weights=detector.MODEL_NAME):
        if weights == detector.WIDE_MODEL:
            raise ConnectionError("offline")
        return [cat]

    def no_scene(*_):
        raise ConnectionError("offline")
    monkeypatch.setattr(detector, "detect", fake)
    monkeypatch.setattr(detector, "whole_photo", no_scene)
    assert detector.detect_photo(np.zeros((8, 8, 3), np.uint8)) == [cat]


def test_merge_keeps_one_answer_per_place():
    whole = [0, 0, 100, 100]
    person, car = _seen("person", .9, whole), _seen("car", .5, [200, 0, 300, 100])
    names = lambda found: [d["name"] for d in found]
    # 同一種東西（Man＝人）與零件（人臉在人裡面）不重複
    assert names(detector.merge([person], [_seen("Man", .95, whole), _seen("Human face", .8, [30, 0, 60, 30])])) == ["人"]
    # 只看到臉時仍然要說
    assert names(detector.merge([], [_seen("Human face", .8, whole)])) == ["人臉"]
    # 同一個位置有不同答案：留信心高的
    assert names(detector.merge([car], [_seen("Teapot", .8, car["box"])])) == ["茶壺"]
    assert names(detector.merge([car], [_seen("Teapot", .4, car["box"])])) == ["汽車"]
    # 原本就很有把握的不會被蓋掉；籠統的說法只有同一個位置才省略
    toilet, table = _seen("toilet", .86, whole), _seen("dining table", .9, whole)
    assert names(detector.merge([toilet], [_seen("Teapot", .99, whole)])) == ["茶壺", "馬桶"]
    assert names(detector.merge([table], [_seen("Food", .5, [10, 10, 40, 40])])) == ["餐桌", "食物"]
    assert names(detector.merge([car], [_seen("Vehicle", .9, car["box"])])) == ["汽車"]
    # 不同位置都留，依信心排序；人不會被衣服取代
    assert names(detector.merge([car], [_seen("Frog", .7, whole)])) == ["青蛙", "汽車"]
    assert names(detector.merge([person], [_seen("Suit", .95, whole)])) == ["西裝", "人"]


def test_label_tables_cover_every_class_and_have_no_leftovers():
    assert len(detector.SCENES) == 1000 and all(detector.SCENES)
    assert set(detector.SAME_AS_COCO.values()) <= set(detector.NAMES)
    assert not set(detector.SAME_AS_COCO) & set(detector.NAMES)


def test_whole_photo_only_answers_when_sure(monkeypatch):
    class Probs:
        top1, top1conf = 897, 0.0                       # 897 = 洗衣機

    class Model:
        def predict(self, *_, **__):
            return [type("R", (), {"probs": Probs, "names": {897: "washer"}})]
    monkeypatch.setattr(detector, "_model", lambda weights: Model())
    image = np.zeros((20, 30, 3), np.uint8)
    Probs.top1conf = .95
    assert detector.whole_photo(image) == [
        {"label": "washer", "name": "洗衣機（整張照片）", "confidence": .95, "box": [0, 0, 30, 20]}]
    assert detector.whole_photo(image, known={"洗衣機"}) == []
    Probs.top1conf = .4
    assert detector.whole_photo(image) == []
