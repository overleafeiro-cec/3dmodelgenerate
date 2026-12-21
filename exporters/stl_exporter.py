import trimesh


def export_stl_bytes(mesh: trimesh.Trimesh) -> bytes:
    if mesh.is_empty or len(mesh.faces)==0: raise ValueError("A malha está vazia.")
    return mesh.export(file_type="stl")
