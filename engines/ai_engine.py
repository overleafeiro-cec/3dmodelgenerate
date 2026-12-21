"""Public AI engine interface used by the application."""
from PIL import Image
import trimesh

from .hunyuan3d_api import (
    Hunyuan3DError,
    check_hunyuan3d_connection,
    generate_hunyuan3d,
)


class AIGenerationNotConfigured(RuntimeError):
    """Compatibility exception retained for optional AI backends."""


def generate(
    image: Image.Image,
    api_url: str = "http://127.0.0.1:8081",
    timeout_seconds: int = 1200,
) -> tuple[trimesh.Trimesh, bytes]:
    """Generate a full mesh through the configured Hunyuan3D-2.1 server."""
    return generate_hunyuan3d(
        image=image, api_url=api_url, timeout_seconds=timeout_seconds
    )


__all__ = [
    "AIGenerationNotConfigured",
    "Hunyuan3DError",
    "check_hunyuan3d_connection",
    "generate",
    "generate_hunyuan3d",
]
