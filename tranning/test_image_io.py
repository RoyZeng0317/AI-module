import cv2
import numpy as np
import pytest

from image_io import imread, imwrite


def test_chinese_path_round_trip(tmp_path):
    path = tmp_path / "電路板 照片.png"
    image = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
    imwrite(path, image)
    assert np.array_equal(imread(path), image)
    assert imread(path, cv2.IMREAD_GRAYSCALE).shape == (10, 10)


def test_unreadable_files_return_none(tmp_path):
    (tmp_path / "空.png").write_bytes(b"")
    (tmp_path / "壞.png").write_bytes(b"not an image")
    assert imread(tmp_path / "沒有.png") is None
    assert imread(tmp_path / "空.png") is None and imread(tmp_path / "壞.png") is None


def test_failed_write_is_not_silent(tmp_path):
    with pytest.raises(OSError):
        imwrite(tmp_path / "沒有的資料夾" / "a.png", np.zeros((2, 2, 3), np.uint8))
