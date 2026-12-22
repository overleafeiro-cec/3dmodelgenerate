import numpy as np
import pytest

from core.face_model import DEFAULT_FACE_LANDMARKS, estimate_face_depth_map
from geometry.mesh_builder import build_depth_mesh


def synthetic_face():
    h, w = 180, 150
    yy, xx = np.mgrid[:h, :w]
    mask = (((xx - 75) / 57) ** 2 + ((yy - 88) / 82) ** 2) <= 1
    shade = np.clip(125 + 36 * np.cos((xx - 75) / 28) - 22 * np.sin(yy / 23), 0, 255).astype(np.uint8)
    rgb = np.dstack((shade, shade, shade))
    return rgb, mask


def test_face_depth_is_finite_and_bounded():
    rgb, mask = synthetic_face()
    depth, cropped = estimate_face_depth_map(rgb, mask, resolution=160)
    assert depth.shape == cropped.shape
    assert np.isfinite(depth).all()
    assert depth[cropped].min() >= 0.04
    assert depth[cropped].max() <= 1.0
    assert np.all(depth[~cropped] == 0)


def test_face_mesh_is_closed():
    rgb, mask = synthetic_face()
    depth, cropped = estimate_face_depth_map(rgb, mask, resolution=160)
    mesh = build_depth_mesh(depth, cropped, width_mm=90, thickness_mm=24)
    assert mesh.is_watertight
    assert mesh.volume > 0


def test_face_landmark_bounds_are_checked():
    rgb, mask = synthetic_face()
    points = dict(DEFAULT_FACE_LANDMARKS)
    points["nose_tip"] = (1.2, 0.5)
    with pytest.raises(ValueError, match="entre 0 e 1"):
        estimate_face_depth_map(rgb, mask, points)


def test_face_detail_strength_is_validated():
    rgb, mask = synthetic_face()
    with pytest.raises(ValueError, match="detalhe"):
        estimate_face_depth_map(rgb, mask, detail_strength=0.7)
