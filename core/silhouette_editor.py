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



def apply_canvas_edit_to_mask(
    image_data: np.ndarray,
    base_mask: np.ndarray,
    target_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Apply transparent canvas brush strokes over an existing black/white mask.

    streamlit-drawable-canvas returns the drawing layer; its background_image
    is rendered behind the layer and is not included in image_data. Treating
    image_data as a complete mask therefore erased the existing selection on
    every edit. This function changes only pixels where the drawing has alpha.
    White strokes add foreground and black strokes erase it.
    """
    data = np.asarray(image_data)
    base = np.asarray(base_mask).astype(bool)
    if data.ndim != 3 or data.shape[2] < 3:
        raise ValueError("O canvas não devolveu uma imagem RGB válida.")
    if base.ndim != 2 or not base.any():
        if base.ndim != 2:
            raise ValueError("A máscara base deve ser uma matriz 2D.")
    if target_shape is None:
        target_shape = base.shape
    target_h, target_w = int(target_shape[0]), int(target_shape[1])
    if target_h < 1 or target_w < 1:
        raise ValueError("Dimensões de destino inválidas.")

    values = data.astype(np.float32)
    if values.size and float(np.nanmax(values)) <= 1.0:
        values *= 255.0
    gray = values[:, :, :3].mean(axis=2)
    if data.shape[2] >= 4:
        touched = values[:, :, 3] >= 8.0
    else:
        # RGB canvas payloads are treated as flattened images for compatibility
        # with older component releases.
        touched = np.ones(gray.shape, dtype=bool)

    canvas_h, canvas_w = gray.shape
    current = cv2.resize(
        base.astype(np.uint8), (canvas_w, canvas_h), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    current[touched] = gray[touched] >= 127.0
    restored = cv2.resize(
        current.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST
    )
    return restored.astype(bool)
