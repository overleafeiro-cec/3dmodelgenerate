import numpy as np
from PIL import Image

from core.silhouette_editor import (
    apply_canvas_edit_to_mask,
    apply_silhouette_alpha,
    canvas_image_to_mask,
    mask_to_canvas_image,
)


def test_mask_canvas_round_trip():
    original = np.zeros((90, 130), dtype=bool)
    original[15:75, 35:105] = True
    canvas = mask_to_canvas_image(original, max_side=70)
    recovered = canvas_image_to_mask(np.asarray(canvas), original.shape)
    assert recovered.shape == original.shape
    assert recovered.mean() > 0.20
    assert recovered.mean() < 0.60
    assert recovered[45, 65]
    assert not recovered[2, 2]


def test_canvas_brush_add_and_erase_are_readable():
    canvas = np.zeros((20, 30, 4), dtype=np.uint8)
    canvas[:, :, 3] = 255
    canvas[5:15, 8:22, :3] = 255
    mask = canvas_image_to_mask(canvas, (40, 60))
    assert mask.shape == (40, 60)
    assert mask[20, 30]
    assert not mask[0, 0]


def test_mask_becomes_transparent_background():
    image = Image.new("RGB", (20, 20), "red")
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:15, 5:15] = True
    cutout = apply_silhouette_alpha(image, mask)
    alpha = np.asarray(cutout)[:, :, 3]
    assert alpha[10, 10] == 255
    assert alpha[0, 0] == 0


def test_transparent_canvas_strokes_modify_only_painted_pixels():
    base = np.zeros((40, 60), dtype=bool)
    base[8:32, 10:50] = True

    overlay = np.zeros((40, 60, 4), dtype=np.uint8)
    # White stroke adds a disconnected area.
    overlay[2:6, 2:20, :3] = 255
    overlay[2:6, 2:20, 3] = 255
    # Black stroke erases a strip from the already selected object.
    overlay[15:25, 25:30, 3] = 255

    edited = apply_canvas_edit_to_mask(overlay, base)
    assert edited[3, 5]
    assert not edited[18, 27]
    assert edited[18, 20]
    assert edited[18, 35]
    assert not edited[0, 0]


def test_transparent_canvas_preserves_empty_mask_until_user_adds():
    base = np.zeros((20, 30), dtype=bool)
    overlay = np.zeros((20, 30, 4), dtype=np.uint8)
    overlay[5:10, 10:16, :3] = 255
    overlay[5:10, 10:16, 3] = 255

    edited = apply_canvas_edit_to_mask(overlay, base, (40, 60))
    assert edited.shape == (40, 60)
    assert edited[12, 25]
    assert not edited[0, 0]
