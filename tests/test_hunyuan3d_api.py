import base64
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import trimesh
from PIL import Image

import engines.hunyuan3d_api as api


def test_hunyuan_client_posts_cutout_and_reads_glb(monkeypatch):
    source_mesh = trimesh.creation.box(extents=[1, 2, 3])
    glb_bytes = source_mesh.export(file_type="glb")
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["payload"] = json
        captured["timeout"] = timeout
        return SimpleNamespace(ok=True, content=glb_bytes, status_code=200, text="")

    monkeypatch.setattr(api.requests, "post", fake_post)
    image = Image.new("RGBA", (16, 16), (255, 0, 0, 0))
    mesh, returned_glb = api.generate_hunyuan3d(image, "http://localhost:8081", 300)

    sent_png = base64.b64decode(captured["payload"]["image"])
    decoded = Image.open(BytesIO(sent_png))
    assert captured["url"] == "http://localhost:8081/generate"
    assert decoded.mode == "RGBA"
    assert captured["timeout"] == (10, 300)
    assert isinstance(mesh, trimesh.Trimesh)
    assert len(mesh.faces) > 0
    assert returned_glb == glb_bytes


def test_hunyuan_client_rejects_invalid_url():
    try:
        api.check_hunyuan3d_connection("not-a-url")
    except api.Hunyuan3DError:
        pass
    else:
        raise AssertionError("Invalid URL should be rejected")
