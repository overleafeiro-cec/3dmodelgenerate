"""Modelagem facial frontal 2.5D guiada por pontos, sem redes neurais ou modelos generativos."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


DEFAULT_FACE_LANDMARKS = {
    "left_eye": (0.34, 0.38),
    "right_eye": (0.66, 0.38),
    "nose_tip": (0.50, 0.59),
    "mouth_center": (0.50, 0.72),
    "chin_center": (0.50, 0.89),
}

_LANDMARK_LABELS = {
    "left_eye": "Olho E",
    "right_eye": "Olho D",
    "nose_tip": "Nariz",
    "mouth_center": "Boca",
    "chin_center": "Queixo",
}


def _gaussian(x: np.ndarray, y: np.ndarray, point: tuple[float, float],
              sigma_x: float, sigma_y: float) -> np.ndarray:
    px, py = point
    return np.exp(
        -0.5 * (((x - px) / max(sigma_x, 1e-4)) ** 2
                + ((y - py) / max(sigma_y, 1e-4)) ** 2)
    ).astype(np.float32)


def _normalize(values: np.ndarray, mask: np.ndarray,
               low_percentile: float = 2.0, high_percentile: float = 98.0) -> np.ndarray:
    selected = values[mask]
    low, high = np.percentile(selected, [low_percentile, high_percentile])
    if high - low < 1e-7:
        return np.full(values.shape, 0.5, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _crop_and_resize(image: np.ndarray, mask: np.ndarray,
                     resolution: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask)
    if xs.size < 100:
        raise ValueError("A máscara facial é pequena demais; mantenha rosto e contorno da cabeça.")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    rgb = image[y0:y1, x0:x1]
    binary = mask[y0:y1, x0:x1].astype(np.uint8)
    scale = min(1.0, float(resolution) / max(rgb.shape[:2]))
    out_w = max(32, int(round(rgb.shape[1] * scale)))
    out_h = max(32, int(round(rgb.shape[0] * scale)))
    rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    binary = cv2.resize(binary, (out_w, out_h), interpolation=cv2.INTER_NEAREST).astype(bool)
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return rgb, binary.astype(bool)




def detect_face_landmarks(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, tuple[float, float]] | None:
    """Locate a frontal face and eyes with classical OpenCV Haar cascades.

    This does not use neural networks or generative models. Nose, mouth and
    chin are estimated proportionally from the detected face box and remain
    editable by the user. Returned points are relative to the mask bounding box.
    """
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 40:
        return None

    image_h, image_w = rgb.shape[:2]
    if mask is None:
        x0, y0, x1, y1 = 0, 0, image_w, image_h
    else:
        foreground = np.asarray(mask).astype(bool)
        if foreground.shape != (image_h, image_w) or int(foreground.sum()) < 100:
            return None
        ys, xs = np.where(foreground)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1

    crop = rgb[y0:y1, x0:x1].astype(np.uint8)
    if min(crop.shape[:2]) < 40:
        return None
    max_side = 1280
    scale = min(1.0, max_side / float(max(crop.shape[:2])))
    if scale < 1.0:
        work = cv2.resize(
            crop,
            (max(40, int(round(crop.shape[1] * scale))),
             max(40, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = crop

    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    cascade_root = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if not cascade_root:
        return None
    face_cascade = cv2.CascadeClassifier(cascade_root + "haarcascade_frontalface_default.xml")
    if face_cascade.empty():
        return None
    min_side = max(32, int(round(min(gray.shape[:2]) * 0.10)))
    try:
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=5,
            minSize=(min_side, min_side), flags=cv2.CASCADE_SCALE_IMAGE,
        )
    except cv2.error:
        return None
    if len(faces) == 0:
        return None

    center_x, center_y = gray.shape[1] * 0.5, gray.shape[0] * 0.5

    def score_face(box: tuple[int, int, int, int]) -> float:
        fx, fy, fw, fh = map(float, box)
        area = fw * fh
        offset = np.hypot(
            (fx + fw * 0.5 - center_x) / max(1.0, gray.shape[1]),
            (fy + fh * 0.5 - center_y) / max(1.0, gray.shape[0]),
        )
        return area * (1.0 - 0.25 * min(1.0, float(offset)))

    fx, fy, fw, fh = max(faces, key=score_face)
    if fw < 24 or fh < 24:
        return None

    eye_points: list[tuple[float, float]] = []
    eye_cascade = cv2.CascadeClassifier(
        cascade_root + "haarcascade_eye_tree_eyeglasses.xml"
    )
    if not eye_cascade.empty():
        face_gray = gray[fy:fy + fh, fx:fx + fw]
        try:
            boxes = eye_cascade.detectMultiScale(
                face_gray, scaleFactor=1.08, minNeighbors=4,
                minSize=(max(8, int(fw * 0.07)), max(8, int(fh * 0.045))),
            )
            candidates = []
            for ex, ey, ew, eh in boxes:
                cx, cy = float(ex + ew * 0.5), float(ey + eh * 0.5)
                if 0.10 * fw <= cx <= 0.90 * fw and 0.10 * fh <= cy <= 0.58 * fh:
                    candidates.append((cx, cy))
            best_pair, best_score = None, -1.0
            for i in range(len(candidates)):
                for j in range(i + 1, len(candidates)):
                    a, b = candidates[i], candidates[j]
                    if a[0] > b[0]:
                        a, b = b, a
                    dx, dy = b[0] - a[0], abs(b[1] - a[1])
                    if dx < 0.22 * fw or dx > 0.78 * fw or dy > 0.20 * fh:
                        continue
                    pair_score = dx / fw - 0.8 * dy / fh - 0.1 * ((a[1] + b[1]) / (2.0 * fh))
                    if pair_score > best_score:
                        best_score, best_pair = pair_score, (a, b)
            if best_pair is not None:
                eye_points = list(best_pair)
        except cv2.error:
            eye_points = []

    if len(eye_points) != 2:
        eye_points = [(0.33 * fw, 0.39 * fh), (0.67 * fw, 0.39 * fh)]

    # Work in coordinates of the original crop, even when the detector resized it.
    face_left, face_top = float(fx) / scale, float(fy) / scale
    face_width, face_height = float(fw) / scale, float(fh) / scale
    eye_global = [
        (x0 + face_left + point[0] / scale,
         y0 + face_top + point[1] / scale)
        for point in eye_points
    ]
    nose_global = (x0 + face_left + 0.50 * face_width,
                   y0 + face_top + 0.59 * face_height)
    mouth_global = (x0 + face_left + 0.50 * face_width,
                    y0 + face_top + 0.77 * face_height)
    chin_global = (x0 + face_left + 0.50 * face_width,
                   y0 + face_top + 0.97 * face_height)

    def normalize_point(point: tuple[float, float]) -> tuple[float, float]:
        nx = (point[0] - x0) / max(1, x1 - x0 - 1)
        ny = (point[1] - y0) / max(1, y1 - y0 - 1)
        return float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))

    eyes = sorted((normalize_point(point) for point in eye_global), key=lambda point: point[0])
    return {
        "left_eye": eyes[0],
        "right_eye": eyes[1],
        "nose_tip": normalize_point(nose_global),
        "mouth_center": normalize_point(mouth_global),
        "chin_center": normalize_point(chin_global),
    }


def estimate_face_depth_map(
    image: np.ndarray,
    mask: np.ndarray,
    landmarks: dict[str, tuple[float, float]] | None = None,
    resolution: int = 256,
    detail_strength: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Cria um mapa facial frontal a partir de máscara e 5 pontos ajustados pelo utilizador.

    Coordenadas dos pontos são normalizadas (0..1) dentro do retângulo da máscara.
    A geometria combina uma forma convexa, relevos anatómicos parametrizados e
    microdetalhe fotográfico de baixa amplitude. Não estima a parte posterior da cabeça.
    """
    rgb = np.asarray(image)
    foreground = np.asarray(mask).astype(bool)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("A imagem deve estar no formato RGB.")
    if foreground.ndim != 2 or foreground.shape != rgb.shape[:2]:
        raise ValueError("A máscara deve ter as mesmas dimensões da imagem.")
    if not 96 <= int(resolution) <= 768:
        raise ValueError("A resolução facial deve estar entre 96 e 768.")
    if not 0.0 <= float(detail_strength) <= 0.30:
        raise ValueError("O detalhe fotográfico deve estar entre 0 e 0,30.")
    if foreground.sum() < 100:
        raise ValueError("A máscara está vazia ou pequena demais.")

    points = dict(DEFAULT_FACE_LANDMARKS)
    if landmarks:
        points.update(landmarks)
    required = tuple(DEFAULT_FACE_LANDMARKS)
    for name in required:
        if name not in points or len(points[name]) != 2:
            raise ValueError(f"Ponto facial inválido: {name}.")
        px, py = map(float, points[name])
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            raise ValueError(f"As coordenadas de {name} devem ficar entre 0 e 1.")
        points[name] = (px, py)

    small, valid = _crop_and_resize(rgb.astype(np.uint8), foreground, int(resolution))
    h, w = valid.shape
    if min(h, w) < 32 or valid.sum() < 100:
        raise ValueError("A região facial selecionada é pequena demais.")

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / max(1, w - 1)
    y = yy / max(1, h - 1)

    # A distância ao contorno fornece o volume global da face/cabeça.
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
    cranial = np.power(_normalize(distance, valid), 0.72)

    left_eye = points["left_eye"]
    right_eye = points["right_eye"]
    nose = points["nose_tip"]
    mouth = points["mouth_center"]
    chin = points["chin_center"]

    anatomy = np.zeros((h, w), dtype=np.float32)
    eye_mid = ((left_eye[0] + right_eye[0]) * 0.5, (left_eye[1] + right_eye[1]) * 0.5)
    eye_span = max(0.18, abs(right_eye[0] - left_eye[0]))
    cheek_y = float(np.clip(eye_mid[1] + 0.62 * (nose[1] - eye_mid[1]), 0.0, 1.0))
    cheek_offset = eye_span * 0.52

    # Testa e maçãs do rosto acompanham a localização real dos olhos e do nariz.
    anatomy += 0.060 * _gaussian(x, y, (eye_mid[0], max(0.0, eye_mid[1] - 0.18)), eye_span * 0.72, 0.095)
    anatomy += 0.14 * _gaussian(x, y, (eye_mid[0] - cheek_offset, cheek_y), eye_span * 0.36, 0.085)
    anatomy += 0.14 * _gaussian(x, y, (eye_mid[0] + cheek_offset, cheek_y), eye_span * 0.36, 0.085)
    anatomy += 0.12 * _gaussian(x, y, chin, eye_span * 0.42, 0.065)

    # Órbitas recuadas e arcos supraciliares posicionados pelos marcadores.
    for eye in (left_eye, right_eye):
        anatomy -= 0.12 * _gaussian(x, y, eye, eye_span * 0.22, 0.040)
        anatomy += 0.065 * _gaussian(x, y, (eye[0], max(0.0, eye[1] - 0.050)), eye_span * 0.31, 0.024)

    # Ponte e ponta nasal: a extensão da ponte acompanha a distância entre olhos e nariz.
    bridge_y = eye_mid[1] + 0.48 * (nose[1] - eye_mid[1])
    bridge = (nose[0], float(np.clip(bridge_y, 0.0, 1.0)))
    bridge_length = max(0.07, abs(nose[1] - eye_mid[1]) * 0.72)
    anatomy += 0.24 * _gaussian(x, y, bridge, eye_span * 0.14, bridge_length)
    anatomy += 0.28 * _gaussian(x, y, nose, eye_span * 0.18, 0.050)
    nostril_offset = eye_span * 0.17
    anatomy -= 0.065 * _gaussian(x, y, (nose[0] - nostril_offset, nose[1] + 0.022), eye_span * 0.075, 0.018)
    anatomy -= 0.065 * _gaussian(x, y, (nose[0] + nostril_offset, nose[1] + 0.022), eye_span * 0.075, 0.018)

    # Lábio superior, linha da boca e lábio inferior.
    mouth_width = eye_span * 0.36
    anatomy -= 0.045 * _gaussian(x, y, mouth, mouth_width, 0.020)
    anatomy += 0.085 * _gaussian(x, y, (mouth[0], max(0.0, mouth[1] - 0.018)), mouth_width * 0.82, 0.018)
    anatomy += 0.075 * _gaussian(x, y, (mouth[0], min(1.0, mouth[1] + 0.026)), mouth_width * 0.78, 0.021)

    # Microdetalhe derivado da foto: remove gradientes lentos de iluminação para
    # não transformar sombras globais em sulcos profundos.
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    local_luma = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    gray = local_luma.astype(np.float32) / 255.0
    denoised = cv2.bilateralFilter(gray, 7, 0.07, 5)
    sigma = max(2.0, 0.018 * max(h, w))
    illumination = cv2.GaussianBlur(denoised, (0, 0), sigmaX=sigma, sigmaY=sigma)
    high_pass = denoised - illumination
    valid_detail = np.abs(high_pass[valid])
    scale = max(float(np.percentile(valid_detail, 95)), 1e-3)
    detail = np.clip(high_pass / scale, -1.0, 1.0)

    # Forma convexa é a base; as feições acrescentam volume e recessos localizados.
    depth = 0.63 * cranial + anatomy
    depth += float(detail_strength) * 0.22 * detail
    depth = cv2.bilateralFilter(depth.astype(np.float32), 7, 0.08, 5)
    depth = _normalize(depth, valid, 1.0, 99.0)
    depth = 0.04 + 0.96 * depth
    depth[~valid] = 0.0
    return depth.astype(np.float32), valid


def render_landmark_preview(
    image: Image.Image,
    mask: np.ndarray,
    landmarks: dict[str, tuple[float, float]],
) -> Image.Image:
    """Desenha os pontos faciais sobre a foto para conferência visual."""
    preview = image.convert("RGB").copy()
    foreground = np.asarray(mask).astype(bool)
    if foreground.ndim != 2 or foreground.shape != (preview.height, preview.width) or not foreground.any():
        return preview
    ys, xs = np.where(foreground)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    draw = ImageDraw.Draw(preview)
    colors = {
        "left_eye": "#00D8FF",
        "right_eye": "#00D8FF",
        "nose_tip": "#FFEA00",
        "mouth_center": "#FF5A5F",
        "chin_center": "#70E000",
    }
    radius = max(4, int(round(min(preview.size) * 0.009)))
    for name, (nx, ny) in landmarks.items():
        px = int(round(x0 + float(nx) * max(1, x1 - x0 - 1)))
        py = int(round(y0 + float(ny) * max(1, y1 - y0 - 1)))
        color = colors.get(name, "#FFFFFF")
        draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=color, outline="#111111", width=2)
        label = _LANDMARK_LABELS.get(name, name)
        draw.text((px + radius + 2, py - radius - 2), label, fill=color, stroke_width=1, stroke_fill="#111111")
    return preview
