import numpy as np
from core.depth_estimation import estimate_depth_map
from geometry.mesh_builder import build_depth_mesh


def synthetic():
    h,w=96,112;yy,xx=np.mgrid[:h,:w];cx,cy=56,48
    mask=((xx-cx)/34)**2+((yy-cy)/39)**2<=1
    radial=np.clip(1-(((xx-cx)/34)**2+((yy-cy)/39)**2),0,1)
    shade=np.clip(40+190*radial+20*(xx/w),0,255).astype(np.uint8)
    return np.dstack((shade,shade,shade)),mask


def test_depth_map_is_normalized():
    rgb,mask=synthetic();depth,cropped=estimate_depth_map(rgb,mask,96)
    assert depth.shape==cropped.shape and np.isfinite(depth).all()
    assert depth.min()>=0 and depth.max()<=1
    assert depth[cropped].max()-depth[cropped].min()>.25
    assert np.all(depth[~cropped]==0)


def test_depth_mesh_is_closed():
    rgb,mask=synthetic();depth,cropped=estimate_depth_map(rgb,mask,96)
    mesh=build_depth_mesh(depth,cropped,80,18)
    assert mesh.is_watertight and mesh.volume>0
    assert len(np.unique(np.round(mesh.vertices[:,2],3)))>3


def test_empty_mask_rejected():
    rgb,_=synthetic()
    try: estimate_depth_map(rgb,np.zeros(rgb.shape[:2],bool))
    except ValueError: pass
    else: raise AssertionError("empty mask should fail")


def test_depth_mesh_preserves_wide_object_bounds_at_higher_resolution():
    h, w = 240, 320
    yy, xx = np.mgrid[:h, :w]
    mask = (((xx - 160) / 145) ** 2 + ((yy - 120) / 105) ** 2) <= 1
    depth = np.full((h, w), 0.55, dtype=np.float32)
    mesh = build_depth_mesh(depth, mask, width_mm=120, thickness_mm=20)
    assert mesh.is_watertight
    assert mesh.extents[0] > 105
    assert mesh.extents[1] > 75
    assert mesh.bounds[0, 0] >= -1e-6
    assert mesh.bounds[1, 0] <= 120 + 1e-6
