from PIL import Image
import trimesh


class AIGenerationNotConfigured(RuntimeError):
    pass


def generate(image: Image.Image,prompt: str="") -> trimesh.Trimesh:
    """Ponto de extensão para um backend de imagem-para-3D."""
    del image,prompt
    raise AIGenerationNotConfigured("O motor de IA ainda não está configurado.")
