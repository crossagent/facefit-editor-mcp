"""Versioned, topology-locked 3D Check Zone definition and projection.
No native geometry or source editing. External occlusion is explicit pending unless
source-specific, independently registered visibility has been reviewed.
"""
from pathlib import Path
import base64,hashlib,json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

def sha(b):return hashlib.sha256(b).hexdigest()
def filehash(p):return sha(Path(p).read_bytes())
def canonical(d):return json.dumps(d,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
def read_geometry(path):
 g=json.loads(Path(path).read_bytes());m=g['mesh_viewer'];t=base64.b64decode(m['triangles']);v=base64.b64decode(m['frames']['neutral']['vertices']); tri=np.frombuffer(t,dtype='<u2').reshape(-1,3).astype(np.int32);xyz=np.frombuffer(v,dtype='<f4').reshape(-1,3)
 assert len(tri)==m['triangle_count'] and len(xyz)==m['vertex_count']
 return g,xyz,tri,sha(t)

def build_zones(geometry):
 g,v,t,topo=read_geometry(geometry);p=g['images'][0]['points']; edges=np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]));edges=np.unique(np.sort(edges,axis=1),axis=0);i,j=edges.T;dist=np.linalg.norm(v[i]-v[j],axis=1);graph=coo_matrix((np.r_[dist,dist],(np.r_[i,j],np.r_[j,i])),shape=(len(v),len(v))).tocsr()
 # Width in native immutable review-display coordinates, normalized head height 1.65.
 # Multiple sparse semantic anchors plus geodesic pad, not a 2D polygon or Canny-derived region.
 zones=[]
 def add(name,stage,regions,pad,side=0):
  ids=[x['vertex'] for x in p if x['region'] in regions and (not side or side*v[x['vertex'],0]>0)]
  d=dijkstra(graph,directed=False,indices=np.unique(ids),min_only=True)
  ix=np.flatnonzero(np.mean(d[t],axis=1)<=pad)
  # Keep internal oral geometry and jaw absent from zone irrespective of threshold.
  centers=v[t[ix]].mean(axis=1)
  if name=='lips':ix=ix[(centers[:,1]>-.105)&(centers[:,2]>.30)]
  if name.startswith('nose'):ix=ix[(centers[:,1]>.075)&(centers[:,2]>.25)]
  if name.startswith('ear'):ix=ix[side*v[t[ix]].mean(axis=1)[:,0]>.26]
  zones.append({'id':name,'stage':stage,'seed_landmark_regions':regions,'seed_vertex_ids':sorted(set(ids)),'pad_display_units':pad,'triangle_ids':ix.tolist(),'vertex_ids':np.unique(t[ix]).tolist()})
 for side,zh,sign in [('left','左',1),('right','右',-1)]:
  add('brow-'+side,2,[zh+'眉'],.065,sign)
  add('eye-'+side,2,[zh+'眼眶',zh+'眼下'],.05,sign)
  add('ear-'+side,2,['耳朵',zh+'耳前'],.075,sign)
 add('lips',2,['上嘴唇','下嘴唇','上唇周围','下唇周围'],.04)
 add('nose',2,['鼻部'],.048)
 add('nose-lighting',3,['鼻部'],.12)
 # For alar receiver region, the three-dimensional broad nose cap includes nearby cheeks.
 # Separate side options derived from fixed 3-D midline, never from candidate render.
 for side,sign in [('left',1),('right',-1)]:
  base=zones[-1] if side=='left' else next(x for x in zones if x['id']=='nose-lighting')
  ix=np.array(base['triangle_ids']); c=v[t[ix]].mean(axis=1);ix=ix[(sign*c[:,0]>=0)&(c[:,1]<.29)]
  zones.append({'id':'nose-wing-'+side,'stage':3,'seed_landmark_regions':['鼻部'],'seed_vertex_ids':[int(i) for i in base['seed_vertex_ids'] if sign*v[i,0]>=0],'pad_display_units':.12,'triangle_ids':ix.tolist(),'vertex_ids':np.unique(t[ix]).tolist()})
 out={'schema':'FaceFit-3d-check-zone-v1','version':'v001-proposed','geometry_sha256':filehash(geometry),'topology_sha256':topo,'identity_sha256':g['mesh_viewer']['identity_sha256'],'vertex_count':len(v),'triangle_count':len(t),'metadata':{'status':'proposed_pending_human','source':'immutable native 729 GLR semantic seed IDs + geodesic surface padding','position_space':'native normalized display; 3D native vertex IDs/triangle indices immutable','exclusions':['jaw','face outer silhouette','background','mouth internal surfaces (not targeted)'],'note':'Zones may overlap; each zone scored separately. Self-visibility is not external visibility.'},'zones':zones}
 return out

def project_frame(vertices,K,w2c):
 v=np.asarray(vertices,dtype=np.float64);k=np.asarray(K,dtype=np.float64);w=np.asarray(w2c,dtype=np.float64)
 c=v@w[:3,:3].T+w[:3,3];q=c@k.T
 return q[:,:2]/q[:,2,None],c[:,2]

def verify_pose(pose,frame,points):
 n=np.load(pose,allow_pickle=False);i=np.flatnonzero(n['frames']==frame);assert len(i)==1,(pose,frame)
 i=int(i[0]);v=n['vertices'][0,i,0];K=n['K'][0,i,0];w=n['w2c'][0,i,0];xy,z=project_frame(v,K,w);indices=np.array([p['vertex'] for p in points]);gt=n['landmark_proj'][0,i,0];err=np.linalg.norm(xy[indices]-gt,axis=1)
 assert np.isfinite(err).all() and np.max(err)<.002, (frame,float(np.max(err)))
 return xy,z,{'frame':int(frame),'max_landmark_reprojection_px':float(np.max(err)),'median_landmark_reprojection_px':float(np.median(err)),'pose_sha256':filehash(pose)}

def raster_triangle_ids(xy,z,tri,width,height,box=None):
 # Full mesh depth for occluders; true reciprocal-Z interpolation at pixel centers.
 x0,y0,x1,y1=box or (0,0,width,height); assert 0<=x0<x1<=width and 0<=y0<y1<=height
 dep=np.full((y1-y0,x1-x0),-np.inf,np.float32); ids=np.full(dep.shape,-1,np.int32)
 p=xy[tri]-[x0,y0]; zz=z[tri];lo=np.maximum(np.floor(p.min(1)).astype(int),[0,0]);hi=np.minimum(np.ceil(p.max(1)).astype(int),[x1-x0-1,y1-y0-1]);good=np.all(zz>0,axis=1)&np.all(lo<=hi,axis=1)
 for ti in np.flatnonzero(good):
  a,b,c=p[ti];u,v=lo[ti];r,s=hi[ti];den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
  if abs(den)<1e-11:continue
  Y,X=np.ogrid[v:s+1,u:r+1];X=X+.5;Y=Y+.5
  l=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;m=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;n=1-l-m
  q=l/zz[ti,0]+m/zz[ti,1]+n/zz[ti,2];block=dep[v:s+1,u:r+1];take=(l>=-1e-7)&(m>=-1e-7)&(n>=-1e-7)&(q>block)
  block[take]=q[take];ids[v:s+1,u:r+1][take]=ti
 return ids,dep
def masks_from_ids(ids,zones,stage):
 for o in zones['zones']:
  if o['stage']==stage:yield o['id'], np.isin(ids,np.asarray(o['triangle_ids'],dtype=np.int32)) & (ids>=0)

DEFAULT_ZONE_LABELS={
 'brow-left':'左眉','brow-right':'右眉',
 'eye-left':'左眼','eye-right':'右眼',
 'lips':'唇','nose':'鼻',
 'ear-left':'左耳','ear-right':'右耳',
 'nose-lighting':'鼻部光照',
}

def build_zones_from_anchors(vertices,triangles,anchors_spec,*,geometry_sha256='',version='v002-aligned'):
 """Backend-agnostic 3D Check Zone builder on any frozen head mesh (no 729-point dependency).

 `anchors_spec` maps zone_id -> dict(stage=2|3, points_xyz=np.ndarray(M,3), radius=float,
 optional label=str, optional filter_fn=callable(centers_xyz)->bool_mask).
 """
 v=np.asarray(vertices,dtype=np.float64);t=np.asarray(triangles,dtype=np.int32)
 edges=np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]));edges=np.unique(np.sort(edges,axis=1),axis=0)
 i,j=edges.T;dist=np.linalg.norm(v[i]-v[j],axis=1)
 graph=coo_matrix((np.r_[dist,dist],(np.r_[i,j],np.r_[j,i])),shape=(len(v),len(v))).tocsr()
 centers=v[t].mean(axis=1)
 zones=[]
 for zid,spec in anchors_spec.items():
  pts=np.asarray(spec['points_xyz'],dtype=np.float64).reshape(-1,3)
  # Nearest mesh vertex per anchor point
  seed_ids=sorted({int(np.argmin(np.linalg.norm(v-p,axis=1))) for p in pts})
  d=dijkstra(graph,directed=False,indices=seed_ids,min_only=True)
  ix=np.flatnonzero(np.mean(d[t],axis=1)<=float(spec['radius']))
  fn=spec.get('filter_fn')
  if fn is not None and len(ix):
   ix=ix[np.asarray(fn(centers[ix]),dtype=bool)]
  zones.append({
   'id':zid,
   'label':spec.get('label',DEFAULT_ZONE_LABELS.get(zid,zid)),
   'stage':int(spec.get('stage',2)),
   'seed_vertex_ids':seed_ids,
   'pad_units':float(spec['radius']),
   'triangle_ids':ix.tolist(),
   'vertex_ids':np.unique(t[ix]).tolist() if len(ix) else [],
  })
 topo=sha(t.astype('<u2',copy=False).tobytes()) if len(v)<=65535 else sha(t.astype('<u4',copy=False).tobytes())
 return {
  'schema':'FaceFit-3d-check-zone-v1',
  'version':version,
  'geometry_sha256':geometry_sha256,
  'topology_sha256':topo,
  'vertex_count':int(len(v)),
  'triangle_count':int(len(t)),
  'zones':zones,
 }

def project_check_zones(vertices_posed,triangles,zones,K,w2c,width,height,box=None,stage=2):
 """Project 3D Check Zones to per-zone binary masks in an exact pinhole camera viewport."""
 xy,depth=project_frame(vertices_posed,K,w2c)
 ids,_=raster_triangle_ids(xy,depth,np.asarray(triangles,dtype=np.int32),int(width),int(height),box)
 return {zid:mask for zid,mask in masks_from_ids(ids,zones,stage)}
