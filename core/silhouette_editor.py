"""Helpers for the interactive foreground-mask editor."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def mask_to_canvas_image(mask: np.ndarray, max_side: int = 680) -> Image.Image:
    """Render a binary silhouette as a black/white canvas background."""
    binary = np.asarray(mask).astype(bool)
    if binary.ndim != 2 or not binary.any():
        if binary.ndim != 2:
            raise ValueError("A máscara deve ser uma matriz 2D.")
    if max_side < 64:
        raise ValueError("O tamanho máximo do canvas deve ser pelo menos 64 px.")
    h, w = binary.shape
    scale = min(1.0, float(max_side) / max(h, w))
    out_w, out_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(binary.astype(np.uint8), (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    pixels = (resized * 255).astype(np.uint8)
    return Image.fromarray(np.repeat(pixels[:, :, None], 3, axis=2), mode="RGB")


def canvas_image_to_mask(image_data: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Convert the black/white drawable-canvas bitmap back to original image size."""
    data = np.asarray(image_data)
    if data.ndim != 3 or data.shape[2] < 3:
        raise ValueError("O canvas não devolveu uma imagem RGB válida.")
    values = data.astype(np.float32)
    if values.size and float(np.nanmax(values)) <= 1.0:
        values *= 255.0
    rgb = values[:, :, :3]
    foreground = rgb.mean(axis=2) >= 127.0
    if data.shape[2] >= 4:
        foreground &= values[:, :, 3] >= 8.0
    h, w = int(target_shape[0]), int(target_shape[1])
    if h < 1 or w < 1:
        raise ValueError("Dimensões de destino inválidas.")
    restored = cv2.resize(foreground.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return restored.astype(bool)


def apply_silhouette_alpha(image: Image.Image, mask: np.ndarray) -> Image.Image:
    """Create an RGBA cut-out PNG using the edited mask as its alpha channel."""
    rgb = image.convert("RGBA")
    binary = np.asarray(mask).astype(bool)
    if binary.ndim != 2:
        raise ValueError("A máscara deve ser uma matriz 2D.")
    if binary.shape != (rgb.height, rgb.width):
        binary = cv2.resize(
            binary.astype(np.uint8), (rgb.width, rgb.height), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    result = rgb.copy()
    result.putalpha(Image.fromarray((binary.astype(np.uint8) * 255), mode="L"))
    return result
