import cv2
import numpy as np
from PIL import Image

from core.segmentation import segment_main_object


def test_segmentation_runs_at_reduced_size_and_returns_original_dimensions(monkeypatch):
    seen = {}

    def fake_grabcut(image, mask, rect, background_model, foreground_model, iterations, mode):
        seen["shape"] = image.shape[:2]
        mask[:] = cv2.GC_BGD
        mask[240:560, 560:1040] = cv2.GC_FGD

    monkeypatch.setattr(cv2, "grabCut", fake_grabcut)
    image = Image.fromarray(np.full((2000, 4000, 3), 120, dtype=np.uint8))
    mask = segment_main_object(image, max_dimension=1600)

    assert seen["shape"] == (800, 1600)
    assert mask.shape == (2000, 4000)
    assert mask.dtype == bool
    assert mask.mean() > 0.005
    assert mask.mean() < 0.5


def test_segmentation_rejects_invalid_max_dimension():
    image = Image.fromarray(np.full((100, 100, 3), 120, dtype=np.uint8))
    try:
        segment_main_object(image, max_dimension=64)
    except ValueError as exc:
        assert "128" in str(exc)
    else:
        raise AssertionError("invalid max_dimension should fail")
