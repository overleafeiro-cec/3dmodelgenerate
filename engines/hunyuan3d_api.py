"""Client for the official Tencent Hunyuan3D-2.1 HTTP API.

The model and its weights run in a separate Hunyuan3D server process. This
application only sends a user-selected image and receives a GLB mesh.
"""
from __future__ import annotations

import base64
from io import BytesIO
from urllib.parse import urlparse

import requests
import trimesh
from PIL import Image


class Hunyuan3DError(RuntimeError):
    """Raised when the configured Hunyuan3D service cannot generate a model."""


def _validated_base_url(api_url: str) -> str:
    base = api_url.strip().rstrip("/")
    parsed = urlparse(base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise Hunyuan3DError("Informe um endereço HTTP/HTTPS válido para a API Hunyuan3D.")
    return base


def check_hunyuan3d_connection(api_url: str, timeout: float = 5.0) -> str:
    """Check the official API server /health endpoint and return its status."""
    base = _validated_base_url(api_url)
    try:
        response = requests.get(f"{base}/health", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise Hunyuan3DError(
            f"Não foi possível contactar {base}/health. Confirme se api_server.py está em execução. Detalhe: {exc}"
        ) from exc
    status = str(payload.get("status", "unknown"))
    if status.lower() not in {"healthy", "ok"}:
        raise Hunyuan3DError(f"A API respondeu, mas o serviço não está saudável: {payload}")
    return status


def _glb_to_mesh(glb_bytes: bytes) -> trimesh.Trimesh:
    if not glb_bytes.startswith(b"glTF"):
        preview = glb_bytes[:500].decode("utf-8", errors="replace")
        raise Hunyuan3DError(
            "A API não devolveu um ficheiro GLB válido. Resposta recebida: " + preview
        )
    try:
        loaded = trimesh.load(BytesIO(glb_bytes), file_type="glb", force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)
    except Exception as exc:
        raise Hunyuan3DError(f"Não foi possível interpretar a malha GLB devolvida: {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh) or loaded.is_empty or len(loaded.faces) == 0:
        raise Hunyuan3DError("O GLB recebido não contém uma malha triangular utilizável.")
    return loaded


def generate_hunyuan3d(
    image: Image.Image,
    api_url: str = "http://127.0.0.1:8081",
    timeout_seconds: int = 1200,
) -> tuple[trimesh.Trimesh, bytes]:
    """Send a cut-out image to Hunyuan3D-2.1 and return (mesh, original GLB bytes).

    The upstream API accepts a base64-encoded image at POST /generate and
    returns a GLB file. The returned GLB is preserved for download with
    materials; the converted Trimesh is used to create a geometry-only STL.
    """
    base = _validated_base_url(api_url)
    png_buffer = BytesIO()
    image.convert("RGBA").save(png_buffer, format="PNG")
    encoded = base64.b64encode(png_buffer.getvalue()).decode("ascii")
    try:
        response = requests.post(
            f"{base}/generate",
            json={"image": encoded},
            timeout=(10, max(30, int(timeout_seconds))),
        )
    except requests.Timeout as exc:
        raise Hunyuan3DError(
            f"A geração excedeu o limite de {timeout_seconds} segundos. O servidor pode continuar ocupado."
        ) from exc
    except requests.RequestException as exc:
        raise Hunyuan3DError(f"Falha de comunicação com Hunyuan3D: {exc}") from exc

    if not response.ok:
        detail = response.text[:1200]
        try:
            body = response.json()
            detail = str(body.get("text") or body.get("detail") or body.get("message") or body)
        except ValueError:
            pass
        raise Hunyuan3DError(f"Hunyuan3D respondeu com HTTP {response.status_code}: {detail}")

    glb_bytes = bytes(response.content)
    mesh = _glb_to_mesh(glb_bytes)
    return mesh, glb_bytes
