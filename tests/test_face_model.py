import numpy as np
import pytest

from core.face_model import DEFAULT_FACE_LANDMARKS, detect_face_landmarks, estimate_face_depth_map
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


def test_classic_face_detector_returns_none_when_no_face_is_present():
    rgb = np.full((240, 240, 3), 127, dtype=np.uint8)
    mask = np.ones((240, 240), dtype=bool)
    assert detect_face_landmarks(rgb, mask) is None


def test_updated_face_resolution_works_without_truncating_mask():
    rgb, mask = synthetic_face()
    depth, cropped = estimate_face_depth_map(rgb, mask, resolution=640)
    assert depth.shape == cropped.shape
    assert max(depth.shape) <= 640
    assert cropped.any()
    assert np.all(depth[~cropped] == 0)


def test_face_defaults_keep_lower_features_inside_compact_head_bounds():
    assert DEFAULT_FACE_LANDMARKS["mouth_center"][1] <= 0.75
    assert DEFAULT_FACE_LANDMARKS["chin_center"][1] <= 0.90
