"""Create immutable Check Zone surface edit requests; no geometry or scores rewritten."""
import json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from .checkzones import read_geometry,canonical,filehash
def calculate(base_path,geometry_path,request):
 base_path=Path(base_path);base=json.loads(base_path.read_bytes());g,v,t,topo=read_geometry(geometry_path)
 if request.get('schema')!='FaceFit-checkzone-edit-request-v1' or request.get('base_zone_sha256')!=filehash(base_path) or base['geometry_sha256']!=filehash(geometry_path) or base['topology_sha256']!=topo:raise ValueError('stale geometry or zone version')
 stage=request['stage']; assert stage in (2,3)
 allzones={z['id']:z for z in base['zones'] if z['stage']==stage};enabled=request['enabled_zone_ids'];sizes=request.get('size_multipliers',{})
 if len(set(enabled))!=len(enabled) or any(k not in allzones for k in enabled) or any(k not in enabled for k in sizes):raise ValueError('unknown or inactive edit zone')
 if any(type(a) not in (float,int) or not math.isfinite(a) or not .5<=a<=2 for a in sizes.values()):raise ValueError('multiplier outside [0.5,2]')
 edges=np.vstack((t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]));edges=np.unique(np.sort(edges,axis=1),axis=0);i,j=edges.T;d=np.linalg.norm(v[i]-v[j],axis=1);graph=coo_matrix((np.r_[d,d],(np.r_[i,j],np.r_[j,i])),shape=(len(v),len(v))).tocsr();cent=v[t].mean(1)
 zones=[];changes=[]
 for original in base['zones']:
  z=dict(original);key=z['id']
  if z['stage']!=stage:zones.append(z);continue
  if key not in enabled:changes.append({'zone':key,'state':'disabled'});continue
  scale=sizes.get(key,1.)
  if scale!=1.:
   radius=original['pad_display_units']*scale;distance=dijkstra(graph,directed=False,indices=np.unique(z['seed_vertex_ids']),min_only=True)
   ids=np.flatnonzero(distance[t].mean(axis=1)<=radius);c=cent[ids]
   if key=='lips':ids=ids[(c[:,1]>-.105)&(c[:,2]>.30)]
   if key.startswith('nose'):ids=ids[(c[:,1]>.075)&(c[:,2]>.25)]
   if key.startswith('ear'):ids=ids[(1 if key.endswith('left') else -1)*c[:,0]>.26]
   if key.startswith('nose-wing'):ids=ids[((1 if key.endswith('left') else -1)*c[:,0]>=0)&(c[:,1]<.29)]
   prev=set(original['triangle_ids']);new=set(ids.tolist());new=prev|new if scale>1 else prev&new
   if not new or len(new)>len(t)*.25:raise ValueError('empty or exceeds semantic region safety cap')
   z['triangle_ids']=sorted(new);z['vertex_ids']=np.unique(t[z['triangle_ids']]).tolist();z['pad_display_units']=radius
   changes.append({'zone':key,'before_triangles':len(prev),'after_triangles':len(new),'scale':scale})
  zones.append(z)
 if not any(z['stage']==stage for z in zones):raise ValueError('at least one active region needed to make scoring version')
 out=dict(base);out['zones']=zones;out['parent_zone_sha256']=filehash(base_path);out['version']='draft-'+hashlib.sha256(canonical(request)).hexdigest()[:16];out['metadata']=dict(base['metadata'],status='DRAFT_REPROJECT_REVIEW_REQUIRED',edit_request=request,changes=changes);return out
def create(base,geometry,request,destination,confirmed=False):
 draft=calculate(base,geometry,request)
 if confirmed is not True:return {'status':'preview_only','changes':draft['metadata']['changes'],'approved':False}
 p=Path(destination);p.mkdir(exist_ok=False);q=p/'zone-definition.json';q.write_bytes(canonical(draft));return {'status':'DRAFT_REPROJECT_REVIEW_REQUIRED','zone_sha256':filehash(q),'path':str(q),'changes':draft['metadata']['changes'],'approved':False}
