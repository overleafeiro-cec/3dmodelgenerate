from __future__ import annotations

import hashlib
import io
import os
import sys
from pathlib import Path

# Allow running this file from any working directory (including Windows).
# The project root contains the sibling packages: core, engines, exporters and geometry.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas

from core.depth_estimation import estimate_depth_map
from core.face_model import (
    DEFAULT_FACE_LANDMARKS,
    detect_face_landmarks,
    estimate_face_depth_map,
    render_landmark_preview,
)
from core.photogrammetry import PhotogrammetryError, reconstruct_with_colmap
from core.segmentation import segment_main_object
from core.silhouette_editor import (
    apply_canvas_edit_to_mask,
    apply_silhouette_alpha,
    mask_to_canvas_image,
)
from engines.ai_engine import Hunyuan3DError, check_hunyuan3d_connection, generate
from exporters.stl_exporter import export_stl_bytes
from geometry.mesh_builder import (
    build_depth_mesh,
    build_heightmap_mesh,
    build_silhouette_extrusion,
    image_to_heightmap,
)


def _sample_faces_for_preview(faces: np.ndarray, max_faces: int = 50000) -> np.ndarray:
    """Sample faces across the entire mesh, never just its first rows/region."""
    face_array = np.asarray(faces)
    if len(face_array) <= max_faces:
        return face_array
    indices = np.linspace(0, len(face_array) - 1, num=max_faces, dtype=np.int64)
    return face_array[indices]


st.set_page_config(page_title="3DModelGenerate", page_icon="🧊", layout="wide")
st.title("3DModelGenerate")
st.caption("Reconstrução geométrica clássica, fotogrametria multi-vista e exportação para impressão 3D.")

workflow = st.radio(
    "Escolha o tipo de reconstrução",
    ["Uma fotografia", "Várias fotografias (fotogrametria sem IA)"],
    horizontal=True,
)

if workflow == "Várias fotografias (fotogrametria sem IA)":
    st.header("Fotogrametria clássica — COLMAP + SIFT + MVS")
    st.write(
        "Carregue várias fotografias do mesmo objeto, tiradas de posições diferentes. "
        "O COLMAP estima as posições das câmaras, combina pontos correspondentes e cria uma malha densa."
    )
    photo_files = st.file_uploader(
        "Fotografias do objeto (JPG, PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="photogrammetry_uploads",
    )

    # Initialize one independent, editable foreground mask for every uploaded view.
    photo_records = []
    for index, item in enumerate(photo_files or []):
        content = item.getvalue()
        digest = hashlib.sha256(content).hexdigest()[:16]
        try:
            oriented = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
        except Exception as exc:
            st.error(f"Não foi possível abrir '{item.name}': {exc}")
            continue
        mask_state_key = f"multiview_mask_{digest}"
        note_state_key = f"multiview_mask_note_{digest}"
        version_state_key = f"multiview_mask_version_{digest}"
        if mask_state_key not in st.session_state:
            try:
                st.session_state[mask_state_key] = segment_main_object(oriented)
                st.session_state[note_state_key] = "Máscara inicial criada automaticamente com GrabCut."
            except Exception as exc:
                st.session_state[mask_state_key] = np.zeros((oriented.height, oriented.width), dtype=bool)
                st.session_state[note_state_key] = (
                    f"Seleção automática falhou: {exc}. Use o pincel branco para marcar o objeto."
                )
        st.session_state.setdefault(version_state_key, 0)
        photo_records.append({
            "index": index,
            "name": item.name,
            "content": content,
            "digest": digest,
            "image": oriented,
            "mask_key": mask_state_key,
            "note_key": note_state_key,
            "version_key": version_state_key,
        })

    photo_batch_id = hashlib.sha256(
        "|".join(record["digest"] for record in photo_records).encode("utf-8")
    ).hexdigest()[:12] if photo_records else "empty"

    if photo_records:
        st.subheader("Remoção de fundo e máscaras por fotografia")
        st.write(
            "O GrabCut cria uma seleção inicial independente para cada vista. "
            "Escolha uma fotografia, corrija o contorno com o pincel e repita nas restantes."
        )
        valid_mask_count = sum(
            1 for record in photo_records
            if 0.002 <= float(np.asarray(st.session_state[record["mask_key"]]).mean()) <= 0.998
        )
        st.metric("Máscaras com seleção válida", f"{valid_mask_count}/{len(photo_records)}")
        selected_photo = st.selectbox(
            "Fotografia para revisar",
            options=list(range(len(photo_records))),
            format_func=lambda i: (
                f"{i + 1}/{len(photo_records)} — {photo_records[i]['name']} "
                f"({100.0 * float(np.asarray(st.session_state[photo_records[i]['mask_key']]).mean()):.1f}% selecionado)"
            ),
            key=f"multiview_selected_photo_{photo_batch_id}",
        )
        record = photo_records[selected_photo]
        current_mask = np.asarray(st.session_state[record["mask_key"]]).astype(bool)
        draft_key = (
            f"multiview_mask_draft_{record['digest']}_"
            f"{st.session_state[record['version_key']]}"
        )
        st.session_state.setdefault(draft_key, current_mask.copy())
        preview_col, mask_col = st.columns(2)
        with preview_col:
            st.image(record["image"], caption="Fotografia original", width="stretch")
        with mask_col:
            st.image(
                mask_to_canvas_image(current_mask, max_side=520),
                caption="Máscara atual: branco = objeto, preto = fundo",
                width="stretch",
            )
        st.caption(st.session_state[record["note_key"]])
        auto_col, reset_col = st.columns(2)
        if auto_col.button("Detectar novamente nesta foto", width="stretch", key=f"redo_{record['digest']}"):
            try:
                st.session_state[record["mask_key"]] = segment_main_object(record["image"])
                st.session_state[record["note_key"]] = "Máscara automática recalculada."
            except Exception as exc:
                st.session_state[record["note_key"]] = f"Falha na seleção automática: {exc}"
                st.error(str(exc))
            st.session_state[record["version_key"]] += 1
            st.rerun()
        if reset_col.button("Limpar máscara desta foto", width="stretch", key=f"clear_{record['digest']}"):
            st.session_state[record["mask_key"]] = np.zeros(
                (record["image"].height, record["image"].width), dtype=bool
            )
            st.session_state[record["note_key"]] = "Máscara limpa; pinte o objeto de branco."
            st.session_state[record["version_key"]] += 1
            st.rerun()

        brush_col, size_col = st.columns([1, 1])
        with brush_col:
            brush_action = st.radio(
                "Pincel",
                ["Adicionar objeto", "Remover fundo"],
                horizontal=True,
                key=f"multiview_brush_action_{record['digest']}",
            )
        with size_col:
            multiview_brush_width = st.slider(
                "Espessura do pincel",
                2, 72, 18, 1,
                key=f"multiview_brush_width_{record['digest']}",
            )
        mask_canvas = mask_to_canvas_image(current_mask, max_side=720)
        canvas_result = st_canvas(
            fill_color="rgba(0,0,0,0)",
            stroke_width=multiview_brush_width,
            stroke_color="#FFFFFF" if brush_action == "Adicionar objeto" else "#000000",
            background_image=mask_canvas,
            background_image_fit="contain",
            update_streamlit=True,
            height=mask_canvas.height,
            width=mask_canvas.width,
            drawing_mode="freedraw",
            key=f"multiview_mask_canvas_{record['digest']}_{st.session_state[record['version_key']]}",
            return_image_data=True,
        )
        if canvas_result is not None and canvas_result.image_data is not None:
            try:
                # image_data contains brush strokes only; the background_image
                # is not sent by streamlit-drawable-canvas. Merge strokes over
                # the last saved mask instead of interpreting the overlay as a full mask.
                draft_mask = apply_canvas_edit_to_mask(
                    canvas_result.image_data,
                    current_mask,
                    (record["image"].height, record["image"].width),
                )
                st.session_state[draft_key] = draft_mask
            except ValueError as exc:
                st.warning(f"Não foi possível aplicar a edição: {exc}")

        draft_mask = np.asarray(st.session_state[draft_key]).astype(bool)
        has_pending_edits = not np.array_equal(draft_mask, current_mask)
        if has_pending_edits:
            st.warning("Há alterações no pincel que ainda não foram salvas.")
        if st.button(
            "Salvar edição desta máscara",
            type="secondary",
            disabled=not has_pending_edits,
            width="stretch",
            key=f"save_multiview_mask_{record['digest']}_{st.session_state[record['version_key']]}",
        ):
            st.session_state[record["mask_key"]] = draft_mask.copy()
            st.session_state[record["note_key"]] = "Edição manual salva."
            st.session_state[record["version_key"]] += 1
            st.rerun()

        st.caption(
            "Revise todas as imagens usando o seletor acima. Máscaras quase vazias ou que cobrem "
            "praticamente a fotografia inteira impedem a reconstrução. Salve cada máscara antes de trocar de foto."
        )
    else:
        st.info("Carregue pelo menos 3 fotografias para criar e revisar as máscaras individuais.")
    col1, col2, col3 = st.columns(3)
    with col1:
        colmap_executable = st.text_input(
            "Executável COLMAP",
            value=os.getenv("COLMAP_EXECUTABLE", "colmap"),
            help="Use 'colmap' se estiver no PATH, ou informe o caminho completo.",
        )
        quality = st.selectbox("Qualidade", ["MEDIUM", "HIGH", "LOW", "EXTREME"], index=1)
    with col2:
        target_dimension = st.slider("Dimensão máxima do modelo (mm)", 20, 300, 100)
        use_gpu = st.checkbox("Usar CUDA/GPU", value=True)
    with col3:
        timeout_minutes = st.slider("Tempo limite (minutos)", 10, 240, 120, 10)
        st.metric("Fotografias carregadas", len(photo_files) if photo_files else 0)

    st.info(
        "Captura recomendada: 20–80 fotos, objeto visível em pelo menos 3 vistas, "
        "sobreposição elevada entre imagens, foco nítido e iluminação constante. "
        "Mova a câmara à volta do objeto (não apenas a rode no mesmo ponto). "
        "Corrija uma máscara em cada foto. O fundo é substituído por uma cor neutra "
        "nas imagens usadas pelo estéreo denso; objetos transparentes ou muito brilhantes continuam difíceis."
    )
    if not use_gpu:
        st.warning(
            "O modo CPU pode calcular as etapas esparsas, mas a reconstrução densa PatchMatch "
            "do COLMAP normalmente exige uma build com CUDA. A qualidade e a disponibilidade podem ser limitadas."
        )

    if st.button("Reconstruir a partir das fotografias", type="primary", width="stretch"):
        if not photo_files or len(photo_files) < 3:
            st.error("Selecione pelo menos 3 fotografias diferentes.")
        elif len(photo_records) != len(photo_files):
            st.error("Uma ou mais fotografias não puderam ser abertas. Remova-as e carregue novamente.")
        else:
            input_images = [(item.name, item.getvalue()) for item in photo_files]
            input_masks = [
                np.asarray(st.session_state[record["mask_key"]]).astype(bool)
                for record in photo_records
            ]
            invalid_masks = [
                record["name"] for record, mask_array in zip(photo_records, input_masks)
                if float(mask_array.mean()) < 0.002 or float(mask_array.mean()) > 0.998
            ]
            if invalid_masks:
                st.error(
                    "Corrija as máscaras antes da reconstrução. Seleção inválida em: "
                    + ", ".join(invalid_masks)
                )
                st.stop()
            try:
                with st.spinner(
                    "A executar SIFT, estimativa das câmaras, estéreo multi-vista e construção da malha. "
                    "Este processo pode demorar."
                ):
                    mesh, ply_bytes, texture_bundle, reconstruction_log = reconstruct_with_colmap(
                        input_images,
                        colmap_executable=colmap_executable,
                        quality=quality,
                        target_max_dimension_mm=float(target_dimension),
                        use_gpu=use_gpu,
                        timeout_seconds=int(timeout_minutes * 60),
                        masks=input_masks,
                    )
                st.session_state["photogrammetry_mesh"] = mesh
                st.session_state["photogrammetry_ply"] = ply_bytes
                st.session_state["photogrammetry_texture_bundle"] = texture_bundle
                st.session_state["photogrammetry_summary"] = reconstruction_log
                st.success("Reconstrução multi-vista concluída.")
            except PhotogrammetryError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Falha inesperada na fotogrametria: {exc}")

    reconstructed = st.session_state.get("photogrammetry_mesh")
    if reconstructed is not None:
        st.subheader("Modelo reconstruído")
        vertices, faces = reconstructed.vertices, reconstructed.faces
        display_faces = _sample_faces_for_preview(faces, 50000)
        figure = go.Figure(
            data=[
                go.Mesh3d(
                    x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                    i=display_faces[:, 0], j=display_faces[:, 1], k=display_faces[:, 2],
                    flatshading=True,
                )
            ]
        )
        figure.update_layout(
            scene=dict(aspectmode="data", xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)"),
            height=600, margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(figure, width="stretch")
        st.write({
            "Vértices": int(len(reconstructed.vertices)),
            "Faces": int(len(reconstructed.faces)),
            "Malha fechada": bool(reconstructed.is_watertight),
            "Dimensões (mm)": [round(float(value), 2) for value in reconstructed.extents],
        })
        st.download_button(
            "Descarregar STL",
            data=export_stl_bytes(reconstructed),
            file_name="3dmodelgenerate-photogrammetry.stl",
            mime="model/stl",
            type="primary",
        )
        st.download_button(
            "Descarregar PLY",
            data=st.session_state["photogrammetry_ply"],
            file_name="3dmodelgenerate-photogrammetry.ply",
            mime="application/octet-stream",
        )
        texture_bundle = st.session_state.get("photogrammetry_texture_bundle")
        if texture_bundle:
            st.download_button(
                "Descarregar pacote com textura fotográfica (PLY + atlas)",
                data=texture_bundle,
                file_name="3dmodelgenerate-textured-colmap.zip",
                mime="application/zip",
            )
        else:
            st.caption("A geometria foi criada; o atlas de textura não ficou disponível nesta execução.")
        with st.expander("Resumo e registo técnico da reconstrução"):
            st.code(st.session_state["photogrammetry_summary"])
    st.stop()

uploaded = st.file_uploader("Selecione uma imagem", type=["png", "jpg", "jpeg"], key="single_image_upload")
if uploaded is None:
    st.info("Carregue uma imagem para começar ou selecione a fotogrametria multi-vista.")
    st.stop()

try:
    image_bytes = uploaded.getvalue()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
except Exception as exc:
    st.error(f"Não foi possível abrir a imagem: {exc}")
    st.stop()

image_id = hashlib.sha256(image_bytes).hexdigest()[:12]
if st.session_state.get("active_image_id") != image_id:
    st.session_state["active_image_id"] = image_id
    st.session_state["generated_mesh"] = None
    st.session_state["generated_glb"] = None

left, right = st.columns([1, 1])
with left:
    st.image(image, caption="Imagem original", width="stretch")

face_landmarks = None
with right:
    mode = st.radio(
        "Modo de geração",
        [
            "Relevo 2.5D",
            "Extrusão de silhueta",
            "Reconstrução própria (profundidade estimada)",
            "Rosto humano (guiado, sem IA)",
            "Geração completa por IA (Hunyuan3D-2.1)",
            "Geração por IA (Hunyuan3D-2mini-Turbo — CPU)",
        ],
    )
    width_mm = st.slider("Largura do modelo (mm)", 20, 200, 100)

    if mode == "Relevo 2.5D":
        base_mm = st.slider("Espessura da base (mm)", 1.0, 10.0, 2.0, 0.5)
        relief_mm = st.slider("Altura máxima do relevo (mm)", 0.0, 30.0, 8.0, 0.5)
        resolution = st.slider("Resolução da malha", 32, 768, 256, 32)
        invert = st.checkbox("Inverter alturas (escuro mais alto)", value=False)
    elif mode == "Extrusão de silhueta":
        thickness_mm = st.slider("Profundidade da extrusão (mm)", 2.0, 40.0, 10.0, 1.0)
    elif mode == "Reconstrução própria (profundidade estimada)":
        thickness_mm = st.slider("Profundidade máxima estimada (mm)", 4.0, 60.0, 20.0, 1.0)
        resolution = st.slider("Resolução da reconstrução", 64, 768, 384, 32)
        lighting_weight = st.slider("Peso da iluminação na estimativa", 0.0, 0.85, 0.30, 0.05)
        detail_strength = st.slider("Realce de detalhes locais", 0.0, 0.40, 0.12, 0.02)
    elif mode == "Rosto humano (guiado, sem IA)":
        thickness_mm = st.slider("Profundidade máxima do relevo facial (mm)", 10.0, 60.0, 28.0, 1.0)
        resolution = st.slider("Resolução da superfície facial", 128, 768, 512, 32)
        detail_strength = st.slider("Detalhes fotográficos", 0.0, 0.30, 0.08, 0.01)
        st.info(
            "Relevo facial frontal 2,5D. O localizador clássico procura o rosto e os olhos; "
            "você pode corrigir os cinco marcadores na prévia ao lado. "
            "Uma foto não contém dados suficientes para reconstruir o verso da cabeça."
        )
    else:
        mini_cpu_mode = mode == "Geração por IA (Hunyuan3D-2mini-Turbo — CPU)"
        api_url = st.text_input(
            "URL do servidor Hunyuan3D Mini CPU" if mini_cpu_mode else "URL do servidor Hunyuan3D-2.1",
            value=os.getenv(
                "HUNYUAN3D_MINI_API_URL" if mini_cpu_mode else "HUNYUAN3D_API_URL",
                "http://127.0.0.1:8082" if mini_cpu_mode else "http://127.0.0.1:8081",
            ),
            help=(
                "Use http://127.0.0.1:8082 com Run-Mini-API.ps1 no pacote Mini CPU."
                if mini_cpu_mode else
                "Por padrão, usa um servidor Hunyuan3D-2.1 executado nesta máquina."
            ),
        )
        if mini_cpu_mode:
            timeout_seconds = st.slider(
                "Limite de espera da geração Mini CPU (segundos)", 300, 21600, 21600, 300
            )
        else:
            timeout_seconds = st.slider("Limite de espera da geração (segundos)", 120, 1800, 1200, 60)
        if st.button("Testar ligação ao servidor de IA"):
            try:
                status = check_hunyuan3d_connection(api_url)
                st.success(f"Servidor Hunyuan3D disponível: {status}")
            except Hunyuan3DError as exc:
                st.error(str(exc))
        if mini_cpu_mode:
            st.caption(
                "Mini Turbo ONNX em CPU, sem geração de texturas PBR. Em computadores com 4 GB de RAM, "
                "o arquivo de paginação no HD pode tornar a geração muito lenta."
            )
        else:
            st.caption(
                "O servidor Hunyuan3D-2.1 tenta gerar geometria e texturas PBR; se a etapa de textura "
                "falhar, pode devolver a malha sem textura."
            )

needs_silhouette = mode in {
    "Extrusão de silhueta",
    "Reconstrução própria (profundidade estimada)",
    "Rosto humano (guiado, sem IA)",
    "Geração completa por IA (Hunyuan3D-2.1)",
    "Geração por IA (Hunyuan3D-2mini-Turbo — CPU)",
}

mask = None
if needs_silhouette:
    st.subheader("Selecionar a região antes da silhueta")
    st.write(
        "Defina primeiro a área da foto que contém o objeto. A segmentação automática e o pincel "
        "ficarão limitados a esse retângulo."
    )
    with st.expander("Recortar região de interesse", expanded=True):
        roi_col_x, roi_col_y = st.columns(2)
        with roi_col_x:
            roi_x = st.slider(
                "Limites horizontais — X (%)",
                min_value=0, max_value=100, value=(0, 100),
                key=f"silhouette_roi_x_{image_id}",
            )
        with roi_col_y:
            roi_y = st.slider(
                "Limites verticais — Y (%)",
                min_value=0, max_value=100, value=(0, 100),
                key=f"silhouette_roi_y_{image_id}",
            )
        roi_x0 = int(round(image.width * roi_x[0] / 100.0))
        roi_x1 = int(round(image.width * roi_x[1] / 100.0))
        roi_y0 = int(round(image.height * roi_y[0] / 100.0))
        roi_y1 = int(round(image.height * roi_y[1] / 100.0))
        if roi_x1 - roi_x0 < 20 or roi_y1 - roi_y0 < 20:
            st.error("A região selecionada é pequena demais. Aumente a largura e a altura.")
            st.stop()
        selected_region = image.crop((roi_x0, roi_y0, roi_x1, roi_y1))
        st.image(
            selected_region,
            caption=f"Região selecionada: {selected_region.width} × {selected_region.height} px",
            width="stretch",
        )

    roi_signature = hashlib.sha256(
        f"{roi_x0}:{roi_y0}:{roi_x1}:{roi_y1}".encode("ascii")
    ).hexdigest()[:10]
    roi_allowed = np.zeros((image.height, image.width), dtype=bool)
    roi_allowed[roi_y0:roi_y1, roi_x0:roi_x1] = True

    st.subheader("Editar a silhueta")
    st.write("Branco = objeto incluído. Preto = fundo excluído. As pinceladas ficam limitadas à região selecionada.")
    mask_key = f"silhouette_mask_{image_id}_{roi_signature}"
    version_key = f"silhouette_canvas_version_{image_id}_{roi_signature}"
    note_key = f"silhouette_note_{image_id}_{roi_signature}"

    def detect_selected_region() -> np.ndarray:
        local_mask = segment_main_object(selected_region)
        full_mask = np.zeros((image.height, image.width), dtype=bool)
        full_mask[roi_y0:roi_y1, roi_x0:roi_x1] = local_mask
        return full_mask

    if mask_key not in st.session_state:
        try:
            st.session_state[mask_key] = detect_selected_region()
            st.session_state[note_key] = "Seleção inicial criada automaticamente dentro da região escolhida."
        except Exception as exc:
            st.session_state[mask_key] = np.zeros((image.height, image.width), dtype=bool)
            st.session_state[note_key] = (
                f"Seleção automática indisponível: {exc}. Desenhe a silhueta manualmente."
            )

    st.session_state.setdefault(version_key, 0)
    col_auto, col_clear = st.columns(2)
    if col_auto.button("Detectar novamente nesta região", width="stretch"):
        try:
            st.session_state[mask_key] = detect_selected_region()
            st.session_state[note_key] = "Silhueta detectada novamente na região escolhida."
        except Exception as exc:
            st.error(f"Não foi possível detetar o objeto: {exc}")
        st.session_state[version_key] += 1
        st.rerun()
    if col_clear.button("Limpar silhueta", width="stretch"):
        st.session_state[mask_key] = np.zeros((image.height, image.width), dtype=bool)
        st.session_state[note_key] = "Máscara limpa. Pinte o objeto de branco."
        st.session_state[version_key] += 1
        st.rerun()

    note = st.session_state.get(note_key)
    if note:
        st.caption(note)

    brush_action = st.radio(
        "Ação do pincel",
        ["Adicionar à silhueta", "Apagar da silhueta"],
        horizontal=True,
        key=f"silhouette_action_{image_id}_{roi_signature}",
    )
    brush_width = st.slider(
        "Tamanho do pincel", 3, 64, 20, 1,
        key=f"silhouette_brush_{image_id}_{roi_signature}",
    )
    current_mask = np.asarray(st.session_state[mask_key]).astype(bool)
    draft_key = f"silhouette_mask_draft_{image_id}_{roi_signature}_{st.session_state[version_key]}"
    st.session_state.setdefault(draft_key, current_mask.copy())
    canvas_background = mask_to_canvas_image(current_mask, max_side=680)
    canvas_width, canvas_height = canvas_background.size
    canvas_result = st_canvas(
        fill_color="rgba(0,0,0,0)",
        stroke_width=brush_width,
        stroke_color="#FFFFFF" if brush_action == "Adicionar à silhueta" else "#000000",
        background_image=canvas_background,
        background_image_fit="contain",
        update_streamlit=True,
        height=canvas_height,
        width=canvas_width,
        drawing_mode="freedraw",
        key=f"silhouette_canvas_{image_id}_{roi_signature}_{st.session_state[version_key]}",
        return_image_data=True,
    )
    if canvas_result is not None and canvas_result.image_data is not None:
        try:
            draft_mask = apply_canvas_edit_to_mask(
                canvas_result.image_data,
                current_mask,
                (image.height, image.width),
            )
            draft_mask &= roi_allowed
            st.session_state[draft_key] = draft_mask
        except ValueError as exc:
            st.warning(f"Não foi possível ler o desenho: {exc}")

    draft_mask = np.asarray(st.session_state[draft_key]).astype(bool)
    has_pending_edits = not np.array_equal(draft_mask, current_mask)
    if has_pending_edits:
        st.warning("Há alterações no pincel que ainda não foram salvas.")
    if st.button(
        "Salvar edição da silhueta",
        type="secondary",
        disabled=not has_pending_edits,
        width="stretch",
        key=f"save_single_mask_{image_id}_{roi_signature}_{st.session_state[version_key]}",
    ):
        st.session_state[mask_key] = draft_mask.copy()
        st.session_state[note_key] = "Edição manual da silhueta salva."
        st.session_state[version_key] += 1
        st.rerun()

    mask = np.asarray(st.session_state[mask_key]).astype(bool)
    selected_percent = 100.0 * float(mask.mean())
    st.caption(
        f"Área selecionada: {selected_percent:.1f}% da imagem. "
        "Salve a edição antes de gerar o modelo."
    )
    if not mask.any():
        st.warning("A silhueta está vazia. Use o pincel branco para marcar o objeto ou detecte-o novamente.")

# Facial point editing sits below the mask editor, with the photo and markers
# on the left and the individual X/Y controls on the right.
if mode == "Rosto humano (guiado, sem IA)" and mask is not None and mask.any():
    st.subheader("Pontos faciais — prévia e ajuste")
    face_editor_id = f"{image_id}_{roi_signature}"
    face_state_prefix = f"face_landmarks_{face_editor_id}"
    point_names = ("left_eye", "right_eye", "nose_tip", "mouth_center", "chin_center")
    point_labels = {
        "left_eye": "Olho esquerdo",
        "right_eye": "Olho direito",
        "nose_tip": "Ponta do nariz",
        "mouth_center": "Centro da boca",
        "chin_center": "Queixo",
    }

    if f"{face_state_prefix}_initialized" not in st.session_state:
        detected_points = detect_face_landmarks(np.asarray(image), mask)
        initial_points = detected_points or DEFAULT_FACE_LANDMARKS
        st.session_state[f"{face_state_prefix}_initialized"] = True
        st.session_state[f"{face_state_prefix}_status"] = (
            "Rosto frontal detectado automaticamente. Confira os marcadores."
            if detected_points else
            "Não foi encontrado um rosto frontal com confiança suficiente. Foram carregados pontos iniciais para ajuste manual."
        )
        for point_name in point_names:
            px, py = initial_points[point_name]
            st.session_state[f"{face_state_prefix}_{point_name}_x"] = int(round(px * 100))
            st.session_state[f"{face_state_prefix}_{point_name}_y"] = int(round(py * 100))

    if st.button(
        "Detectar rosto novamente",
        key=f"{face_state_prefix}_redetect",
        width="stretch",
    ):
        detected_points = detect_face_landmarks(np.asarray(image), mask)
        if detected_points:
            for point_name in point_names:
                px, py = detected_points[point_name]
                st.session_state[f"{face_state_prefix}_{point_name}_x"] = int(round(px * 100))
                st.session_state[f"{face_state_prefix}_{point_name}_y"] = int(round(py * 100))
            st.session_state[f"{face_state_prefix}_status"] = (
                "Rosto localizado novamente. Revise os pontos antes de gerar."
            )
            st.rerun()
        else:
            st.warning("Não foi detectado um rosto frontal. Ajuste os pontos manualmente ou use uma foto mais frontal e nítida.")

    st.caption(st.session_state[f"{face_state_prefix}_status"])
    face_image_col, face_controls_col = st.columns([1.15, 1.0], gap="large")
    point_values = {}
    with face_controls_col:
        for point_name in point_names:
            st.markdown(f"**{point_labels[point_name]}**")
            x_col, y_col = st.columns(2)
            with x_col:
                point_x = st.slider(
                    "X (%)", 0, 100,
                    key=f"{face_state_prefix}_{point_name}_x",
                )
            with y_col:
                point_y = st.slider(
                    "Y (%)", 0, 100,
                    key=f"{face_state_prefix}_{point_name}_y",
                )
            point_values[point_name] = (point_x / 100.0, point_y / 100.0)
    face_landmarks = point_values
    with face_image_col:
        st.image(
            render_landmark_preview(image, mask, face_landmarks),
            caption="Prévia do rosto — os marcadores usam a caixa da máscara",
            width="stretch",
        )

if mode == "Geração completa por IA (Hunyuan3D-2.1)":
    st.warning(
        "Hunyuan3D-2.1 está sujeito à licença comunitária da Tencent. A licença exclui União Europeia, "
        "Reino Unido e Coreia do Sul; produtos com mais de 1 milhão de utilizadores ativos mensais "
        "precisam de autorização adicional. Consulte a licença antes de usar ou distribuir resultados."
    )
elif mode == "Geração por IA (Hunyuan3D-2mini-Turbo — CPU)":
    st.info(
        "Hunyuan3D-2mini-Turbo via ONNX Runtime CPU. Gera geometria sem texturas. "
        "É uma adaptação experimental para pouca memória; 4 GB de RAM não garantem a conclusão."
    )

if st.button("Gerar modelo 3D", type="primary", width="stretch"):
    try:
        with st.spinner("A processar a imagem e a construir a malha 3D..."):
            generated_glb = None
            if mode == "Relevo 2.5D":
                heights = image_to_heightmap(np.asarray(image), resolution=resolution, invert=invert)
                mesh = build_heightmap_mesh(heights, width_mm, base_mm, relief_mm)
            elif mode == "Extrusão de silhueta":
                if mask is None or not mask.any():
                    raise ValueError("A silhueta está vazia. Selecione o objeto antes de continuar.")
                mesh = build_silhouette_extrusion(mask, width_mm, thickness_mm)
            elif mode == "Reconstrução própria (profundidade estimada)":
                if mask is None or not mask.any():
                    raise ValueError("A silhueta está vazia. Selecione o objeto antes de continuar.")
                depth_map, cropped_mask = estimate_depth_map(
                    np.asarray(image), mask, resolution=resolution,
                    lighting_weight=lighting_weight, detail_strength=detail_strength
                )
                mesh = build_depth_mesh(depth_map, cropped_mask, width_mm, thickness_mm)
            elif mode == "Rosto humano (guiado, sem IA)":
                if mask is None or not mask.any():
                    raise ValueError("A máscara está vazia. Selecione cabeça, orelhas e pescoço.")
                depth_map, cropped_mask = estimate_face_depth_map(
                    np.asarray(image),
                    mask,
                    landmarks=face_landmarks,
                    resolution=resolution,
                    detail_strength=detail_strength,
                )
                mesh = build_depth_mesh(depth_map, cropped_mask, width_mm, thickness_mm)
            else:
                if mask is None or not mask.any():
                    raise ValueError("A silhueta está vazia. Selecione o objeto antes de enviar à IA.")
                cutout = apply_silhouette_alpha(image, mask)
                mesh, generated_glb = generate(
                    cutout, api_url=api_url, timeout_seconds=timeout_seconds
                )
        st.session_state["generated_mesh"] = mesh
        st.session_state["generated_glb"] = generated_glb
        st.session_state["generated_mode"] = mode
        st.success("Modelo 3D gerado.")
    except (Hunyuan3DError, ValueError, RuntimeError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Falha ao gerar o modelo: {exc}")

mesh = st.session_state.get("generated_mesh")
if mesh is not None:
    st.subheader("Pré-visualização 3D")
    vertices, faces = mesh.vertices, mesh.faces
    display_faces = _sample_faces_for_preview(faces, 50000)
    figure = go.Figure(
        data=[
            go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=display_faces[:, 0], j=display_faces[:, 1], k=display_faces[:, 2],
                opacity=1.0, flatshading=True,
            )
        ]
    )
    figure.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis_title="X (mm)", yaxis_title="Y (mm)", zaxis_title="Z (mm)",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=560,
    )
    st.plotly_chart(figure, width="stretch")
    st.write(
        {
            "Modo": st.session_state.get("generated_mode", ""),
            "Vértices": int(len(mesh.vertices)),
            "Triângulos": int(len(mesh.faces)),
            "Malha fechada": bool(mesh.is_watertight),
            "Dimensões (mm)": [round(float(v), 2) for v in mesh.extents],
        }
    )
    st.download_button(
        "Descarregar STL",
        data=export_stl_bytes(mesh),
        file_name="3dmodelgenerate.stl",
        mime="model/stl",
        type="primary",
    )
    glb_data = st.session_state.get("generated_glb")
    if glb_data:
        is_mini_cpu_result = st.session_state.get("generated_mode") == "Geração por IA (Hunyuan3D-2mini-Turbo — CPU)"
        st.download_button(
            "Descarregar GLB sem texturas" if is_mini_cpu_result else "Descarregar GLB com materiais e texturas",
            data=glb_data,
            file_name="3dmodelgenerate-mini-cpu.glb" if is_mini_cpu_result else "3dmodelgenerate-hunyuan.glb",
            mime="model/gltf-binary",
        )
