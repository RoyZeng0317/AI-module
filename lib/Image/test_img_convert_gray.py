"""用合成圖驗證 img_convert_gray.py 能畫出九張特徵圖，點選後門檻與像素值會跟著換。"""
import os
import sys
from types import SimpleNamespace

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import img_convert_gray as icg  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def make_image():
    img = np.full((300, 300, 3), 40, np.uint8)
    cv2.circle(img, (70, 70), 40, (0, 0, 230), -1)
    cv2.rectangle(img, (190, 30), (270, 110), (0, 200, 0), -1)
    return img


def _click(fig, ax, x, y):
    fig.canvas.callbacks.process("button_press_event", SimpleNamespace(name="button_press_event", canvas=fig.canvas, dblclick=False, key=None, x=0, y=0, inaxes=ax, button=1, xdata=x, ydata=y))


def test_shows_all_features_and_reacts_to_clicks():
    icg.show_features(make_image())
    fig = plt.gcf()
    axes = {ax.get_title(): ax for ax in fig.axes}
    assert {"Original", "Canny edges", "Shi-Tomasi corners", "Manual (gray > 127)"} <= set(axes)
    _click(fig, axes["Click to set threshold"], 200, 0)
    assert "Manual (gray > 200)" in {ax.get_title() for ax in fig.axes}
    _click(fig, axes["Grayscale (click to inspect)"], 0, 0)
    values = next(ax for ax in fig.axes if ax.get_title() == "Pixel values (x, y)")
    assert [t.get_text() for t in values.texts] == ["40"] * 49


def test_plain_image_without_corners():
    icg.show_features(np.full((20, 20, 3), 128, np.uint8))
