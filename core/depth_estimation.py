"""Estimativa heurística de profundidade monocular; não usa IA e não é métrica."""
from __future__ import annotations

import cv2
import numpy as np


def _normalize(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    selected = values[valid]
    if selected.size == 0:
        raise ValueError("A máscara não contém pixels de primeiro plano.")
    low, high = np.percentile(selected, [5, 95])
    if high - low < 1e-6:
        return np.full(values.shape, 0.5, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0, 1).astype(np.float32)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    binary = mask.astype(np.uint8)
    h, w = binary.shape
    flood, buffer = binary.copy(), np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, buffer, (0, 0), 1)
    return (binary | (flood == 0).astype(np.uint8)).astype(bool)


def estimate_depth_map(
    image: np.ndarray,
    mask: np.ndarray,
    resolution: int = 160,
    lighting_weight: float = 0.35,
    detail_strength: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Combina volume convexo, contraste local sem iluminação lenta e detalhe de borda.

    O resultado é profundidade relativa: uma foto não permite recuperar escala,
    cavidades ocultas ou o verso do objeto de forma única.
    """
    rgb, foreground = np.asarray(image), np.asarray(mask).astype(bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("A imagem deve ser RGB.")
    if foreground.ndim != 2 or foreground.shape != rgb.shape[:2]:
        raise ValueError("A máscara deve ter as dimensões da imagem.")
    if not 32 <= resolution <= 512:
        raise ValueError("A resolução deve estar entre 32 e 512.")
    if not 0 <= lighting_weight <= 0.85:
        raise ValueError("O peso de iluminação deve estar entre 0 e 0,85.")
    if not 0 <= detail_strength <= 0.40:
        raise ValueError("O realce de detalhes deve estar entre 0 e 0,40.")
    if not foreground.any():
        raise ValueError("Nenhum objeto foi encontrado na máscara.")

    ys, xs = np.where(foreground)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px, py = max(2, int((x1-x0)*0.04)), max(2, int((y1-y0)*0.04))
    h, w = foreground.shape
    x0, x1, y0, y1 = max(0,x0-px), min(w,x1+px), max(0,y0-py), min(h,y1+py)
    crop, mask_crop = rgb[y0:y1,x0:x1].astype(np.uint8), foreground[y0:y1,x0:x1]
    scale = min(1.0, resolution / max(crop.shape[:2]))
    ow, oh = max(32, round(crop.shape[1]*scale)), max(32, round(crop.shape[0]*scale))
    small = cv2.resize(crop, (ow,oh), interpolation=cv2.INTER_AREA)
    m = _fill_holes(cv2.resize(mask_crop.astype(np.uint8),(ow,oh),interpolation=cv2.INTER_NEAREST).astype(bool))
    if min(m.shape) < 3 or m.sum() < 9:
        raise ValueError("O objeto segmentado é pequeno demais.")

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    # CLAHE realça detalhes locais sem depender apenas do contraste global.
    local_luma = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    lum = local_luma.astype(np.float32) / 255.0
    lum = cv2.bilateralFilter(lum, 7, 0.08, 5)

    # Separa variação de iluminação lenta de detalhes locais: sombras muito largas
    # deixam de controlar tanto a geometria, e microcontraste permanece preservado.
    sigma = max(2.0, 0.025 * max(m.shape))
    low_frequency = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma, sigmaY=sigma)
    high_pass = lum - low_frequency
    detail_scale = max(float(np.percentile(np.abs(high_pass[m]), 95)), 1e-3)
    signed_detail = np.clip(high_pass / detail_scale, -1.0, 1.0)
    local_detail = np.clip(0.5 + 0.5 * signed_detail, 0.0, 1.0)

    light = _normalize(lum, m)
    photometric = 0.70 * light + 0.30 * local_detail
    distance = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    centre = np.power(_normalize(distance, m), 0.72).astype(np.float32)
    depth = (1-lighting_weight)*centre + lighting_weight*photometric
    depth += float(detail_strength) * 0.12 * signed_detail

    edge = 0.26 + 0.74*np.clip(distance/max(2.0,0.14*max(m.shape)),0,1)
    depth = cv2.bilateralFilter(depth.astype(np.float32), 7, 0.10, 5)*edge
    depth = np.clip(depth,0,1)
    vals = depth[m]
    low, high = np.percentile(vals,[2,99])
    depth[m] = np.clip((vals-low)/(high-low),0,1) if high > low+1e-6 else 0.5
    depth[~m] = 0
    return depth.astype(np.float32), m
