import numpy as np
from geometry.mesh_builder import build_heightmap_mesh,image_to_heightmap,build_silhouette_extrusion


def test_heightmap_is_watertight():
    hm=np.array([[0,.5,1],[.2,.4,.8],[0,.3,.7]])
    assert build_heightmap_mesh(hm,60,2,5).is_watertight


def test_heightmap_normalized():
    img=np.zeros((40,80,3),np.uint8);img[:,40:]=255
    result=image_to_heightmap(img,32)
    assert result.ndim==2 and result.min()>=0 and result.max()<=1


def test_silhouette_is_watertight():
    mask=np.zeros((80,100),bool);mask[15:65,30:70]=1
    assert build_silhouette_extrusion(mask,80,6).is_watertight
