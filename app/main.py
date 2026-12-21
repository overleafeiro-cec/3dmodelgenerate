from __future__ import annotations
import io
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from core.depth_estimation import estimate_depth_map
from core.segmentation import segment_main_object
from engines.ai_engine import AIGenerationNotConfigured,generate as generate_with_ai
from exporters.stl_exporter import export_stl_bytes
from geometry.mesh_builder import build_depth_mesh,build_heightmap_mesh,build_silhouette_extrusion,image_to_heightmap

st.set_page_config(page_title="3DModelGenerate",page_icon="🧊",layout="wide")
st.title("3DModelGenerate")
st.caption("Converta uma imagem 2D numa malha 3D exportável.")
uploaded=st.file_uploader("Selecione uma imagem",type=["png","jpg","jpeg"])
if uploaded is None:
    st.info("Carregue uma imagem e escolha um modo de geração.");st.stop()
try: image=Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
except Exception as exc:
    st.error(f"Não foi possível abrir a imagem: {exc}");st.stop()
left,right=st.columns(2)
with left: st.image(image,caption="Imagem original",use_container_width=True)
with right:
    mode=st.radio("Modo",["Relevo 2.5D","Extrusão de silhueta","Reconstrução própria (profundidade estimada)","Geração por IA"])
    width=st.slider("Largura (mm)",20,200,100)
    if mode=="Relevo 2.5D":
        base=st.slider("Base (mm)",1.0,10.0,2.0,0.5);relief=st.slider("Altura máxima (mm)",0.0,30.0,8.0,0.5)
        resolution=st.slider("Resolução",32,256,128,16);invert=st.checkbox("Inverter alturas")
    elif mode=="Extrusão de silhueta":
        thickness=st.slider("Profundidade (mm)",2.0,40.0,10.0,1.0);margin=st.slider("Margem (%)",1,20,6)/100
    elif mode=="Reconstrução própria (profundidade estimada)":
        thickness=st.slider("Profundidade máxima (mm)",4.0,60.0,20.0,1.0)
        resolution=st.slider("Resolução",48,256,160,16);lighting=st.slider("Peso da iluminação",0.0,0.85,0.35,0.05)
        margin=st.slider("Margem (%)",1,20,6)/100
        st.caption("A profundidade é estimada a partir do contorno e da luminância; não representa geometria métrica real.")
    else:
        prompt=st.text_input("Descrição opcional")
        st.warning("O motor de IA ainda precisa de um backend configurado.")
if st.button("Gerar modelo",type="primary",use_container_width=True):
    try:
        with st.spinner("A gerar a malha..."):
            preview=None
            if mode=="Relevo 2.5D":
                heights=image_to_heightmap(np.asarray(image),resolution,invert)
                mesh=build_heightmap_mesh(heights,width,base,relief)
            elif mode=="Extrusão de silhueta":
                mask=segment_main_object(image,margin);mesh=build_silhouette_extrusion(mask,width,thickness)
            elif mode=="Reconstrução própria (profundidade estimada)":
                mask=segment_main_object(image,margin)
                preview,cropped=estimate_depth_map(np.asarray(image),mask,resolution,lighting)
                mesh=build_depth_mesh(preview,cropped,width,thickness)
            else: mesh=generate_with_ai(image,prompt)
        st.session_state["mesh"]=mesh;st.session_state["mode"]=mode;st.session_state["depth_preview"]=preview
        st.success("Modelo gerado.")
    except AIGenerationNotConfigured as exc: st.info(str(exc))
    except Exception as exc: st.error(f"Falha ao gerar: {exc}")
mesh=st.session_state.get("mesh")
if mesh is not None:
    st.subheader("Pré-visualização 3D")
    v,f=mesh.vertices,mesh.faces;f=f[:min(len(f),30000)]
    fig=go.Figure(data=[go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=f[:,0],j=f[:,1],k=f[:,2],flatshading=True)])
    fig.update_layout(scene=dict(aspectmode="data",xaxis_title="X (mm)",yaxis_title="Y (mm)",zaxis_title="Z (mm)"),height=560,margin=dict(l=0,r=0,t=0,b=0))
    st.plotly_chart(fig,use_container_width=True)
    preview=st.session_state.get("depth_preview")
    if preview is not None:
        st.subheader("Mapa de profundidade")
        st.image(Image.fromarray(np.uint8(np.clip(preview,0,1)*255)),caption="Branco = maior profundidade relativa.",width=360)
    st.write({"Modo":st.session_state.get("mode"),"Vértices":len(mesh.vertices),"Triângulos":len(mesh.faces),
              "Malha fechada":bool(mesh.is_watertight),"Dimensões (mm)":[round(float(x),2) for x in mesh.extents]})
    st.download_button("Descarregar STL",data=export_stl_bytes(mesh),file_name="3dmodelgenerate.stl",mime="model/stl",type="primary")
