"""Classical multi-view photogrammetry through COLMAP (SIFT + MVS), without neural networks."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageOps


class PhotogrammetryError(RuntimeError):
    """Raised when the classical multi-view reconstruction cannot be completed."""


def locate_colmap(executable: str = "colmap") -> str:
    """Resolve a COLMAP executable name or an explicit path."""
    candidate = executable.strip() or "colmap"
    path = shutil.which(candidate)
    if path:
        return path
    if Path(candidate).is_file():
        return str(Path(candidate).resolve())
    raise PhotogrammetryError(
        "Não encontrei o executável COLMAP. Instale o COLMAP e adicione-o ao PATH, "
        "ou informe o caminho completo do executável no campo correspondente."
    )


def _write_input_images(
    images: Iterable[tuple[str, bytes]],
    folder: Path,
    mask_folder: Path | None = None,
    masks: Iterable[np.ndarray] | None = None,
    background_value: int = 127,
) -> int:
    """Write normalized photos and optional COLMAP masks.

    Masks use True/white for foreground and False/black for background. The
    object is retained while the environment is replaced with a neutral matte
    before dense stereo; COLMAP's mask_path separately excludes background
    keypoints during feature extraction.
    """
    image_items = list(images)
    mask_items = list(masks) if masks is not None else None
    if mask_items is not None and len(mask_items) != len(image_items):
        raise PhotogrammetryError("A quantidade de máscaras deve corresponder à quantidade de fotografias.")
    if not 0 <= int(background_value) <= 255:
        raise PhotogrammetryError("A cor neutra de fundo deve estar entre 0 e 255.")
    if mask_items is not None and mask_folder is None:
        raise PhotogrammetryError("A pasta das máscaras não foi configurada.")

    folder.mkdir(parents=True, exist_ok=True)
    if mask_folder is not None:
        mask_folder.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    count = 0
    for index, (filename, content) in enumerate(image_items):
        if not content:
            continue
        digest = hashlib.sha256(content).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        try:
            image = ImageOps.exif_transpose(Image.open(BytesIO(content))).convert("RGB")
        except Exception as exc:
            raise PhotogrammetryError(f"Não foi possível ler a fotografia '{filename}': {exc}") from exc
        if min(image.size) < 128:
            raise PhotogrammetryError(
                f"A fotografia '{filename}' tem resolução insuficiente (mínimo 128×128 px)."
            )

        count += 1
        output_name = f"view_{count:04d}.jpg"
        if mask_items is not None:
            foreground = np.asarray(mask_items[index]).astype(bool)
            if foreground.ndim != 2 or foreground.shape != (image.height, image.width):
                raise PhotogrammetryError(
                    f"A máscara de '{filename}' deve ter as mesmas dimensões da fotografia "
                    f"({image.width}×{image.height})."
                )
            ratio = float(foreground.mean())
            if ratio < 0.002:
                raise PhotogrammetryError(
                    f"A máscara de '{filename}' está quase vazia. Pinte o objeto de branco antes de reconstruir."
                )
            if ratio > 0.998:
                raise PhotogrammetryError(
                    f"A máscara de '{filename}' cobre quase toda a imagem. Apague o fundo para evitar reconstruí-lo."
                )

            rgb = np.asarray(image).astype(np.float32)
            # Feather only the cutout edge, not the actual COLMAP mask. This
            # avoids a sharp artificial contour in the dense stereo images.
            alpha = cv2.GaussianBlur(foreground.astype(np.float32), (0, 0), sigmaX=1.0)
            alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
            matte = np.full_like(rgb, float(background_value))
            composited = np.clip(rgb * alpha + matte * (1.0 - alpha), 0, 255).astype(np.uint8)
            Image.fromarray(composited, mode="RGB").save(
                folder / output_name, format="JPEG", quality=96, subsampling=0
            )
            # COLMAP convention: image subpath + ".png", black pixels are ignored.
            Image.fromarray((foreground.astype(np.uint8) * 255), mode="L").save(
                mask_folder / f"{output_name}.png", format="PNG"
            )
        else:
            image.save(folder / output_name, format="JPEG", quality=96, subsampling=0)

    if count < 3:
        raise PhotogrammetryError(
            "São necessárias pelo menos 3 fotografias diferentes. Para objetos, recomendo 20–80 vistas com boa sobreposição."
        )
    return count


def _load_colmap_mesh(path: Path) -> trimesh.Trimesh:
    try:
        loaded = trimesh.load(BytesIO(path.read_bytes()), file_type="ply", force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = loaded.dump(concatenate=True)
    except Exception as exc:
        raise PhotogrammetryError(f"Não foi possível abrir a malha PLY criada pelo COLMAP: {exc}") from exc
    if not isinstance(loaded, trimesh.Trimesh) or loaded.is_empty or len(loaded.faces) == 0:
        raise PhotogrammetryError("O COLMAP não produziu uma malha triangular utilizável.")
    return loaded


def _scale_mesh_to_mm(mesh: trimesh.Trimesh, target_max_dimension_mm: float) -> trimesh.Trimesh:
    if target_max_dimension_mm <= 0:
        raise PhotogrammetryError("A dimensão de destino deve ser maior que zero.")
    result = mesh.copy()
    maximum_extent = float(np.max(result.extents))
    if not np.isfinite(maximum_extent) or maximum_extent <= 1e-9:
        raise PhotogrammetryError("A malha reconstruída tem dimensões inválidas.")
    result.apply_scale(float(target_max_dimension_mm) / maximum_extent)
    bounds = result.bounds
    center_x = (float(bounds[0, 0]) + float(bounds[1, 0])) / 2
    center_y = (float(bounds[0, 1]) + float(bounds[1, 1])) / 2
    min_z = float(bounds[0, 2])
    result.apply_translation([-center_x, -center_y, -min_z])
    result.units = "mm"
    return result


def reconstruct_with_colmap(
    images: Iterable[tuple[str, bytes]],
    colmap_executable: str = "colmap",
    quality: str = "HIGH",
    target_max_dimension_mm: float = 100.0,
    use_gpu: bool = True,
    timeout_seconds: int = 7200,
    masks: Iterable[np.ndarray] | None = None,
) -> tuple[trimesh.Trimesh, bytes, bytes | None, str]:
    """Run COLMAP's classical automatic SfM+MVS pipeline and return mesh, PLY bytes and log.

    Uses SIFT (hand-crafted scale-invariant features), incremental structure-from-motion,
    PatchMatch multi-view stereo and Poisson meshing. Optional per-image foreground masks
    are passed to COLMAP's automatic reconstructor and dense stereo fusion; masked RGB inputs
    also receive a neutral matte outside the selected object. No neural feature model or AI
    depth model is selected. Dense PatchMatch reconstruction generally requires a CUDA-capable
    COLMAP build.
    """
    quality = quality.upper().strip()
    if quality not in {"LOW", "MEDIUM", "HIGH", "EXTREME"}:
        raise PhotogrammetryError("Qualidade COLMAP inválida. Escolha LOW, MEDIUM, HIGH ou EXTREME.")
    if timeout_seconds < 60:
        raise PhotogrammetryError("O tempo limite deve ser de pelo menos 60 segundos.")

    with tempfile.TemporaryDirectory(prefix="3dmodelgenerate_colmap_") as temporary:
        workspace = Path(temporary) / "workspace"
        image_dir = workspace / "images"
        mask_dir = workspace / "masks"
        workspace.mkdir(parents=True, exist_ok=True)
        image_count = _write_input_images(
            images, image_dir,
            mask_folder=mask_dir if masks is not None else None,
            masks=masks,
        )
        executable = locate_colmap(colmap_executable)

        command = [
            executable,
            "automatic_reconstructor",
            "--workspace_path", str(workspace),
            "--image_path", str(image_dir),
            "--quality", quality,
            "--data_type", "INDIVIDUAL",
            "--feature", "SIFT",
            "--mapper", "INCREMENTAL",
            "--mesher", "POISSON",
            "--FeatureExtraction.use_gpu", "1" if use_gpu else "0",
            "--FeatureMatching.use_gpu", "1" if use_gpu else "0",
        ]
        if masks is not None:
            command.extend(["--mask_path", str(mask_dir)])
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise PhotogrammetryError(
                f"A reconstrução ultrapassou {timeout_seconds // 60} minutos. "
                "Tente qualidade MEDIUM ou menos fotografias."
            ) from exc
        except OSError as exc:
            raise PhotogrammetryError(f"Não foi possível executar COLMAP: {exc}") from exc

        log = (completed.stdout or "") + "\n" + (completed.stderr or "")
        if completed.returncode != 0:
            hint = (
                " Verifique se COLMAP foi compilado com CUDA; a reconstrução densa PatchMatch "
                "normalmente necessita de GPU CUDA."
                if use_gpu else
                " A reconstrução densa PatchMatch pode não estar disponível sem CUDA. "
                "O modo CPU é significativamente mais limitado."
            )
            raise PhotogrammetryError(
                f"COLMAP terminou com código {completed.returncode}.{hint}\n\n"
                + log[-6000:]
            )

        candidates = [
            workspace / "dense" / "meshed-poisson.ply",
            workspace / "dense" / "meshed-delaunay.ply",
            workspace / "dense" / "meshed-advancing-front.ply",
        ]
        mesh_path = next((path for path in candidates if path.is_file() and path.stat().st_size > 0), None)
        if mesh_path is None:
            raise PhotogrammetryError(
                "O COLMAP terminou sem produzir uma malha densa. Confirme se pelo menos três fotografias "
                "foram registadas e se existe suporte CUDA para PatchMatch.\n\n" + log[-6000:]
            )

        mesh = _scale_mesh_to_mm(_load_colmap_mesh(mesh_path), target_max_dimension_mm)
        try:
            ply_bytes = mesh.export(file_type="ply")
        except Exception as exc:
            raise PhotogrammetryError(f"Não foi possível exportar o resultado PLY: {exc}") from exc
        texture_bundle = None
        texture_log = ""
        texture_output = workspace / "dense" / "textured"
        texture_command = [
            executable,
            "mesh_texturer",
            "--workspace_path", str(workspace / "dense"),
            "--input_path", str(mesh_path),
            "--output_path", str(texture_output),
        ]
        try:
            textured = subprocess.run(
                texture_command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            texture_log = (textured.stdout or "") + "\n" + (textured.stderr or "")
            texture_ply = texture_output / "mesh.ply"
            texture_atlas = texture_output / "texture.png"
            if textured.returncode == 0 and texture_ply.is_file() and texture_atlas.is_file():
                archive = BytesIO()
                with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED) as bundle:
                    for asset in texture_output.rglob("*"):
                        if asset.is_file():
                            bundle.write(asset, arcname=asset.relative_to(texture_output).as_posix())
                    bundle.writestr(
                        "LEIA-ME.txt",
                        "\n".join([
                            "Malha texturizada gerada pelo COLMAP mesh_texturer.",
                            "A malha mesh.ply mantém coordenadas de escala arbitrária da fotogrametria.",
                            f"Para igualar o STL exportado, ajuste a maior dimensão do modelo para {target_max_dimension_mm:.2f} mm.",
                            "O STL fornecido separadamente está normalizado em milímetros e não contém texturas.",
                        ]),
                    )
                texture_bundle = archive.getvalue()
            else:
                texture_log = texture_log[-3000:]
        except (OSError, subprocess.SubprocessError) as exc:
            texture_log = f"Texturização opcional não concluída: {exc}"

        summary = (
            f"Fotografias processadas: {image_count}; máscaras aplicadas: {masks is not None}; "
            f"qualidade: {quality}; vértices: {len(mesh.vertices)}; faces: {len(mesh.faces)}; "
            f"malha fechada: {mesh.is_watertight}."
        )
        if texture_bundle is not None:
            summary += " Atlas de textura fotográfica gerado (mesh.ply + texture.png)."
        else:
            summary += " Atlas de textura não disponível; STL e PLY geométricos foram gerados."
        complete_log = log + "\n\n--- mesh_texturer ---\n" + texture_log
        return mesh, bytes(ply_bytes), texture_bundle, summary + "\n\n" + complete_log[-16000:]
