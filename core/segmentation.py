from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def segment_main_object(
    image: Image.Image,
    margin_fraction: float = 0.06,
    max_dimension: int = 1600,
    iterations: int = 5,
) -> np.ndarray:
    """Segmenta o maior objeto com GrabCut clássico e devolve máscara na resolução original.

    Para pilhas grandes de fotografias, a segmentação é calculada numa cópia reduzida
    (por padrão, máximo de 1600 px no lado maior) e depois ampliada com vizinho mais
    próximo, reduzindo bastante o custo de memória e tempo sem alterar a foto fonte.
    """
    rgb = np.asarray(image.convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("A imagem deve ser RGB.")
    original_h, original_w = rgb.shape[:2]
    if min(original_h, original_w) < 20:
        raise ValueError("A imagem é demasiado pequena para segmentação.")
    if int(max_dimension) < 128:
        raise ValueError("A dimensão máxima da segmentação deve ser de pelo menos 128 px.")
    if int(iterations) < 1 or int(iterations) > 20:
        raise ValueError("As iterações do GrabCut devem ficar entre 1 e 20.")

    scale = min(1.0, float(max_dimension) / max(original_h, original_w))
    if scale < 1.0:
        work_w = max(20, int(round(original_w * scale)))
        work_h = max(20, int(round(original_h * scale)))
        work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_rgb = rgb

    h, w = work_rgb.shape[:2]
    margin_fraction = float(np.clip(margin_fraction, 0.01, 0.20))
    mx, my = max(1, int(w * margin_fraction)), max(1, int(h * margin_fraction))
    rect = (mx, my, max(1, w - 2 * mx), max(1, h - 2 * my))
    mask = np.zeros((h, w), np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR),
            mask, rect, bg, fg, int(iterations), cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as exc:
        raise RuntimeError(f"Falha na segmentação: {exc}") from exc

    binary = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise RuntimeError("Não foi possível identificar o objeto principal.")
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest = (labels == largest_label).astype(np.uint8)
    if float(largest.mean()) < 0.005:
        raise RuntimeError("O objeto identificado é demasiado pequeno.")

    if largest.shape != (original_h, original_w):
        largest = cv2.resize(
            largest, (original_w, original_h), interpolation=cv2.INTER_NEAREST
        )
    return largest.astype(bool)
