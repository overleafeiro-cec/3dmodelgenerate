from __future__ import annotations
import cv2
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import triangulate


def build_heightmap_mesh(height_map: np.ndarray, width_mm: float=100.0,
                         base_mm: float=2.0, relief_mm: float=8.0) -> trimesh.Trimesh:
    heights=np.asarray(height_map,dtype=float)
    if heights.ndim!=2 or min(heights.shape)<2 or width_mm<=0 or base_mm<=0 or relief_mm<0:
        raise ValueError("Mapa ou dimensões inválidas.")
    rows,cols=heights.shape
    values=np.clip(np.nan_to_num(heights,nan=0,posinf=1,neginf=0),0,1)
    depth=width_mm*rows/cols
    xx,yy=np.meshgrid(np.linspace(0,width_mm,cols),np.linspace(depth,0,rows))
    offset=rows*cols
    vertices=np.vstack((np.column_stack((xx.ravel(),yy.ravel(),(base_mm+values*relief_mm).ravel())),
                        np.column_stack((xx.ravel(),yy.ravel(),np.zeros(offset)))))
    faces=[]
    for r in range(rows-1):
        for c in range(cols-1):
            a=r*cols+c;b=(r+1)*cols+c;cc=b+1;d=a+1
            faces.extend(([a,b,cc],[a,cc,d]))
    faces += [[f[0]+offset,f[2]+offset,f[1]+offset] for f in faces.copy()]
    boundary=list(range(cols))+[r*cols+cols-1 for r in range(1,rows)]
    boundary += [(rows-1)*cols+c for c in range(cols-2,-1,-1)]+[r*cols for r in range(rows-2,0,-1)]
    for i,a in enumerate(boundary):
        b=boundary[(i+1)%len(boundary)]
        faces.extend(([a,b,b+offset],[a,b+offset,a+offset]))
    mesh=trimesh.Trimesh(vertices=vertices,faces=np.asarray(faces),process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def build_silhouette_extrusion(mask: np.ndarray,width_mm: float=100.0,
                               thickness_mm: float=10.0,simplify_fraction: float=0.002) -> trimesh.Trimesh:
    binary=np.asarray(mask).astype(bool).astype(np.uint8)
    if binary.ndim!=2 or min(binary.shape)<2 or width_mm<=0 or thickness_mm<=0:
        raise ValueError("Máscara ou dimensões inválidas.")
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: raise ValueError("Nenhuma silhueta encontrada.")
    contour=max(contours,key=cv2.contourArea)
    eps=max(1.0,simplify_fraction*cv2.arcLength(contour,True))
    points=cv2.approxPolyDP(contour,eps,True).reshape(-1,2)
    if len(points)<3: raise ValueError("Silhueta sem pontos suficientes.")
    h,w=binary.shape; dep=width_mm*h/w
    poly=Polygon([(float(x)*width_mm/max(1,w-1),dep-float(y)*dep/max(1,h-1)) for x,y in points]).buffer(0)
    if poly.is_empty or poly.geom_type!="Polygon" or poly.area<=0: raise ValueError("Silhueta inválida.")
    ring=list(poly.exterior.coords)[:-1]; lookup={(float(x),float(y)):i for i,(x,y) in enumerate(ring)}
    caps=[]
    for tri in triangulate(poly):
        if poly.covers(tri):
            try: caps.append([lookup[(float(x),float(y))] for x,y in list(tri.exterior.coords)[:-1]])
            except KeyError: pass
    if not caps: raise ValueError("Falha na triangulação da silhueta.")
    xy=np.asarray(ring); n=len(xy)
    vertices=np.vstack((np.column_stack((xy,np.full(n,thickness_mm))),np.column_stack((xy,np.zeros(n)))))
    faces=list(caps)+[[a+n,c+n,b+n] for a,b,c in caps]
    for i in range(n):
        j=(i+1)%n;faces.extend(([i,j,j+n],[i,j+n,i+n]))
    mesh=trimesh.Trimesh(vertices=vertices,faces=np.asarray(faces),process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def build_depth_mesh(depth_map: np.ndarray,mask: np.ndarray,width_mm: float=100.0,
                     thickness_mm: float=20.0,min_surface_mm: float=0.8) -> trimesh.Trimesh:
    """Cria frente de profundidade variável, traseira plana e laterais fechadas."""
    if width_mm<=0 or thickness_mm<=min_surface_mm or min_surface_mm<=0:
        raise ValueError("Dimensões de profundidade inválidas.")
    depth,binary=np.asarray(depth_map,dtype=float),np.asarray(mask).astype(bool)
    if depth.ndim!=2 or depth.shape!=binary.shape or not binary.any(): raise ValueError("Mapa/máscara inválidos.")
    h,w=binary.shape
    binary=cv2.morphologyEx(binary.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    flood=binary.copy();buf=np.zeros((h+2,w+2),np.uint8);cv2.floodFill(flood,buf,(0,0),1)
    binary=(binary|(flood==0).astype(np.uint8)).astype(bool)
    cells=binary[:-1,:-1]&binary[1:,:-1]&binary[1:,1:]&binary[:-1,1:]
    rr,cc=np.where(cells)
    if len(rr)==0: raise ValueError("Máscara demasiado fina para formar uma superfície.")
    used=np.zeros_like(binary);used[rr,cc]=1;used[rr+1,cc]=1;used[rr+1,cc+1]=1;used[rr,cc+1]=1
    py,px=np.where(used);index=np.full(binary.shape,-1,np.int64);index[py,px]=np.arange(len(px))
    a=index[rr,cc];b=index[rr+1,cc];c=index[rr+1,cc+1];d=index[rr,cc+1]
    top=np.vstack((np.column_stack((a,b,c)),np.column_stack((a,c,d))))
    yspan=width_mm*(h-1)/max(1,w-1)
    x=px*width_mm/max(1,w-1);y=(h-1-py)*yspan/max(1,h-1)
    z=min_surface_mm+np.clip(np.nan_to_num(depth[py,px],nan=0,posinf=1,neginf=0),0,1)*(thickness_mm-min_surface_mm)
    front=np.column_stack((x,y,z));rear=np.column_stack((x,y,np.zeros_like(z)));n=len(front)
    directed=np.vstack((top[:,[0,1]],top[:,[1,2]],top[:,[2,0]]))
    _,first,count=np.unique(np.sort(directed,axis=1),axis=0,return_index=True,return_counts=True)
    edges=directed[first[count==1]];sides=[]
    for start,end: sides.extend(([start,end,end+n],[start,end+n,start+n]))
    mesh=trimesh.Trimesh(vertices=np.vstack((front,rear)),
                         faces=np.vstack((top,top[:,::-1]+n,np.asarray(sides,dtype=np.int64))),process=True)
    mesh.remove_unreferenced_vertices();trimesh.repair.fix_normals(mesh)
    if mesh.is_empty or not mesh.is_watertight: raise RuntimeError("A malha não ficou fechada; tente outra imagem.")
    return mesh


def image_to_heightmap(image: np.ndarray,resolution: int=160,invert: bool=False) -> np.ndarray:
    arr=np.asarray(image)
    if arr.ndim==3: gray=cv2.cvtColor(arr.astype(np.uint8),cv2.COLOR_RGB2GRAY)
    elif arr.ndim==2: gray=arr.astype(np.uint8)
    else: raise ValueError("Formato de imagem não suportado.")
    if not 16<=resolution<=512: raise ValueError("Resolução deve estar entre 16 e 512.")
    h,w=gray.shape;nw=min(resolution,w);nh=max(2,round(h*nw/w))
    if nh>resolution: nh=resolution;nw=max(2,round(w*nh/h))
    values=cv2.resize(gray,(nw,nh),interpolation=cv2.INTER_AREA).astype(float)/255
    return 1-values if invert else values
