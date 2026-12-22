from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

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
        captured.setdefault("commands", []).append(command)
        if command[1] == "automatic_reconstructor":
            mask_dir = Path(command[command.index("--mask_path") + 1])
            image_dir = Path(command[command.index("--image_path") + 1])
            assert (mask_dir / "view_0001.jpg.png").is_file()
            assert (mask_dir / "view_0002.jpg.png").is_file()
            prepared = np.asarray(Image.open(image_dir / "view_0001.jpg").convert("RGB"))
            assert np.allclose(prepared[2, 2], [127, 127, 127], atol=2)
            assert np.allclose(prepared[80, 80], [120, 80, 40], atol=2)
        if command[1] == "mesh_texturer":
            output = Path(command[command.index("--output_path") + 1])
            output.mkdir(parents=True)
            source = Path(command[command.index("--input_path") + 1])
            (output / "mesh.ply").write_bytes(source.read_bytes())
            (output / "texture.png").write_bytes(b"\\x89PNG\\r\\n\\x1a\\n")
            return type("Result", (), {"returncode": 0, "stdout": "textured", "stderr": ""})()
        captured["command"] = command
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
    foreground = np.zeros((160, 160), dtype=bool)
    foreground[30:130, 30:130] = True
    masks = [foreground.copy() for _ in photos]
    mesh, ply_bytes, texture_bundle, log = photo.reconstruct_with_colmap(
        photos, quality="MEDIUM", target_max_dimension_mm=50, use_gpu=True, masks=masks
    )
    command = captured["command"]
    assert captured["commands"][1][1] == "mesh_texturer"
    assert command[1] == "automatic_reconstructor"
    assert command[command.index("--feature") + 1] == "SIFT"
    assert command[command.index("--mesher") + 1] == "POISSON"
    assert command[command.index("--quality") + 1] == "MEDIUM"
    assert "--mask_path" in command
    assert "--ImageReader.mask_path" not in command
    assert max(mesh.extents) == pytest.approx(50.0)
    assert mesh.bounds[0, 2] == pytest.approx(0.0)
    assert ply_bytes.startswith(b"ply")
    assert "Fotografias processadas: 3" in log
    assert texture_bundle is not None
    with ZipFile(BytesIO(texture_bundle)) as archive:
        assert "mesh.ply" in archive.namelist()
        assert "texture.png" in archive.namelist()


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


def test_mask_writer_uses_colmap_naming_and_neutral_background(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    foreground = np.zeros((160, 160), dtype=bool)
    foreground[32:128, 32:128] = True
    photos = [
        ("a.jpg", _image_bytes((120, 80, 40))),
        ("b.jpg", _image_bytes((30, 90, 150))),
        ("c.jpg", _image_bytes((180, 160, 120))),
    ]
    count = photo._write_input_images(
        photos, image_dir, mask_folder=mask_dir, masks=[foreground] * 3
    )
    assert count == 3
    mask = np.asarray(Image.open(mask_dir / "view_0001.jpg.png").convert("L"))
    prepared = np.asarray(Image.open(image_dir / "view_0001.jpg").convert("RGB"))
    assert mask[0, 0] == 0
    assert mask[80, 80] == 255
    assert np.allclose(prepared[2, 2], [127, 127, 127], atol=2)
    assert np.allclose(prepared[80, 80], [120, 80, 40], atol=2)


def test_mask_writer_rejects_wrong_dimensions(tmp_path):
    photos = [
        ("a.jpg", _image_bytes()),
        ("b.jpg", _image_bytes((0, 0, 0))),
        ("c.jpg", _image_bytes((30, 200, 10))),
    ]
    wrong_mask = np.ones((32, 32), dtype=bool)
    with pytest.raises(photo.PhotogrammetryError, match="mesmas dimensões"):
        photo._write_input_images(
            photos, tmp_path / "images", tmp_path / "masks", [wrong_mask] * 3
        )


def test_mask_writer_rejects_empty_mask(tmp_path):
    photos = [
        ("a.jpg", _image_bytes()),
        ("b.jpg", _image_bytes((0, 0, 0))),
        ("c.jpg", _image_bytes((30, 200, 10))),
    ]
    empty_mask = np.zeros((160, 160), dtype=bool)
    with pytest.raises(photo.PhotogrammetryError, match="quase vazia"):
        photo._write_input_images(
            photos, tmp_path / "images", tmp_path / "masks", [empty_mask] * 3
        )
