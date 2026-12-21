from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

import core.photogrammetry as photo


def _image_bytes(color=(120, 80, 40)):
    buffer = BytesIO()
    Image.new("RGB", (160, 160), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_colmap_requires_three_distinct_photos():
    photos = [("a.jpg", _image_bytes())]
    with pytest.raises(photo.PhotogrammetryError, match="pelo menos 3"):
        photo.reconstruct_with_colmap(photos)


def test_duplicate_images_are_not_counted_twice():
    photos = [("one.jpg", _image_bytes()), ("same.jpg", _image_bytes()), ("third.jpg", _image_bytes((0, 0, 0)))]
    with pytest.raises(photo.PhotogrammetryError, match="pelo menos 3"):
        photo.reconstruct_with_colmap(photos)


def test_colmap_command_uses_sift_and_automatic_reconstruction(monkeypatch):
    captured = {}

    def fake_locate(_):
        return "/usr/bin/colmap"

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        workspace = Path(command[command.index("--workspace_path") + 1])
        dense = workspace / "dense"
        dense.mkdir(parents=True)
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.export(dense / "meshed-poisson.ply")
        return type("Result", (), {"returncode": 0, "stdout": "ok", "stderr": ""})()

    monkeypatch.setattr(photo, "locate_colmap", fake_locate)
    monkeypatch.setattr(photo.subprocess, "run", fake_run)
    photos = [
        ("one.jpg", _image_bytes()),
        ("two.jpg", _image_bytes((0, 0, 0))),
        ("three.jpg", _image_bytes((30, 200, 10))),
    ]
    mesh, ply_bytes, log = photo.reconstruct_with_colmap(
        photos, quality="MEDIUM", target_max_dimension_mm=50, use_gpu=True
    )
    command = captured["command"]
    assert command[1] == "automatic_reconstructor"
    assert command[command.index("--feature") + 1] == "SIFT"
    assert command[command.index("--mesher") + 1] == "POISSON"
    assert command[command.index("--quality") + 1] == "MEDIUM"
    assert max(mesh.extents) == pytest.approx(50.0)
    assert mesh.bounds[0, 2] == pytest.approx(0.0)
    assert ply_bytes.startswith(b"ply")
    assert "Fotografias processadas: 3" in log


def test_colmap_failure_reports_log(monkeypatch):
    monkeypatch.setattr(photo, "locate_colmap", lambda _: "/usr/bin/colmap")
    monkeypatch.setattr(
        photo.subprocess, "run",
        lambda *a, **k: type("Result", (), {"returncode": 1, "stdout": "", "stderr": "CUDA error"})(),
    )
    photos = [
        ("one.jpg", _image_bytes()),
        ("two.jpg", _image_bytes((0, 0, 0))),
        ("three.jpg", _image_bytes((30, 200, 10))),
    ]
    with pytest.raises(photo.PhotogrammetryError, match="CUDA error"):
        photo.reconstruct_with_colmap(photos)
