"""Versioned Check Zone add-on, retaining original FaceFit MCP and frozen candidate."""
from pathlib import Path
from uuid import uuid4
from datetime import datetime,timezone
import argparse,json,base64
from mcp.types import ToolAnnotations
from facefit_editor.editor_server import make_server,Editor
from facefit_editor.production import ProductionReview
from .checkzones import filehash,canonical
URI='ui://facefit-check-zone/review.html'
def register_checkzone(m,workspace,zone_dir,curve_dir,production_manifest,integrity_manifest,source_manifest=None,skin_manifest=None,skin_output=None):
 root=Path(workspace).resolve(strict=True);zroot=Path(zone_dir).resolve(strict=True);croot=Path(curve_dir).resolve(strict=True)
 editor=Editor(root);pm=editor.path(production_manifest);pmd=json.loads(pm.read_bytes());geometry=editor.path(pmd['geometry_review']['path']);geom_hash=filehash(geometry)
 if pmd['geometry_review']['sha256']!=geom_hash:raise ValueError('production geometry hash mismatch')
 integrity=editor.path(integrity_manifest);integrity_hash=filehash(integrity);ledger=json.loads(integrity.read_bytes())
 if ledger.get('schema')!='FaceFit-checkzone-artifact-lock-v1' or ledger.get('production_manifest_sha256')!=filehash(pm):raise ValueError('candidate/artifact lock mismatch')
 original_state=(zroot,croot,integrity,integrity_hash,ledger)
 source=editor.path(source_manifest) if source_manifest else None
 if source and ledger.get('source_manifest_sha256')!=filehash(source):raise ValueError('source manifest lock mismatch')
 def verified(base,category,rel):
  x=(base/rel).resolve();expected=ledger.get(category,{}).get(rel)
  if not x.is_relative_to(base) or not x.is_file() or not expected or filehash(x)!=expected:raise ValueError('missing or changed checkzone artifact: '+str(rel))
  return x
 def zpath(rel):
  return verified(zroot,'zone_files',rel)
 def load():
  z=json.loads(zpath('zone-definition.json').read_bytes());e=json.loads(zpath('projection-evidence.json').read_bytes())
  if filehash(integrity)!=integrity_hash or filehash(pm)!=ledger['production_manifest_sha256']:raise ValueError('immutable review version changed')
  if e['zone_sha256']!=filehash(zpath('zone-definition.json')) or z['geometry_sha256']!=geom_hash:raise ValueError('zone geometry hash mismatch')
  from .checkzones import read_geometry
  _,vertices,triangles,topology=read_geometry(geometry)
  if z['topology_sha256']!=topology or z['vertex_count']!=len(vertices) or z['triangle_count']!=len(triangles):raise ValueError('zone topology mismatch')
  ids=set()
  for a in z['zones']:
   if a['id'] in ids or a['stage'] not in (2,3) or not a['triangle_ids'] or any(type(i) is not int or not 0<=i<len(triangles) for i in a['triangle_ids']):raise ValueError('invalid zone definition')
   ids.add(a['id'])
  return z,e
 def status():
  z,e=load();result={'schema':z['schema'],'version':z['version'],'zone_sha256':e['zone_sha256'],'geometry_sha256':z['geometry_sha256'],'topology_sha256':z['topology_sha256'],'pending_external_visibility':True,'confirmed':False,'zones':[{'id':x['id'],'stage':x['stage'],'triangles':len(x['triangle_ids'])} for x in z['zones']],'frames':[{'stage':x['stage'],'frame':x['frame'],'region_count':len(x['regions']),'pose_reprojection_px':x['pose']['max_landmark_reprojection_px']} for x in e['frames']],'benchmark':e['benchmark']}
  if skin is not None:result['stage2_skin_benchmark']=skin['benchmark'];result['stage2_skin_pending']=True;result['stage2_skin_frames']=[f['frame'] for f in skin['frames']] if skin['zone_sha256']==e['zone_sha256'] else []
  return result
 def uri(rel):return 'data:image/png;base64,'+base64.b64encode(zpath(rel).read_bytes()).decode()
 def curve_data():
  d=json.loads(verified(croot,'curve_files','curve-evidence.json').read_bytes());z,e=load()
  if d['zone_sha256']!=e['zone_sha256'] or d['core_evidence_sha256']!=filehash(zpath('projection-evidence.json')):raise ValueError('curve/core mismatch')
  return d
 def curi(rel):
  x=verified(croot,'curve_files',rel);return 'data:image/png;base64,'+base64.b64encode(x.read_bytes()).decode()
 skin=None;skinroot=None;skinseed=None;skinlock=None
 if skin_manifest is not None:
  from .skin_edges import generate
  from .checkzone_projection import source_ref
  if not skin_output:raise ValueError('skin output required')
  skinseed=editor.path(skin_manifest);skinroot=(root/skin_output).resolve()
  if not skinroot.is_relative_to(root):raise ValueError('skin output outside workspace')
  zz,ee=load()
  for ff in ee['frames']:
   if ff['stage']==2:
    for rr in ff['regions']:zpath(rr['mask_path'])
  skin=generate(root,skinseed,zroot,skinroot)
  skinlock=filehash(skinroot/'skin-evidence.json')
 def skin_data():
  if skin is None:return None
  zz,ee=load()
  if skin['zone_sha256']!=ee['zone_sha256']:return None
  if filehash(skinroot/'skin-evidence.json')!=skinlock or filehash(skinseed)!=skin['input_sha256']:raise ValueError('skin evidence changed')
  for f in json.loads(skinseed.read_bytes())['frames']:
   for k in ('source','render','visible_skin','frozen_coverage','source_visibility'):
    if f.get(k):source_ref(root,f[k])
  for f in skin['frames']:
   for k in ('model','source_raw','model_raw','support','comparison'):source_ref(skinroot,f[k])
   for r in f['regions']:
    source_ref(skinroot,r['mask']);source_ref(skinroot,r['curve'])
  return skin
 def skin_uri(ref):
  return 'data:image/png;base64,'+base64.b64encode(source_ref(skinroot,ref).read_bytes()).decode()
 def payload(embedded):
  zones,e=load();p=ProductionReview(Editor(root));p.open(production_manifest);p=p.payload(embedded=False)
  sd=skin_data();si={f["frame"]:f for f in sd["frames"]} if sd else {}
  frames=[];curves=curve_data();cindex={(x['stage'],x['frame']):x for x in curves['frames']}
  for f in e['frames']:
   dir=f['dir'];row={**f,'original_image':uri(dir+'/original.png'),'canny_image':uri(dir+'/canny-zones.png'),'model_image':uri(dir+'/model.png') if (zroot/dir/'model.png').is_file() else None,'regions':[dict(x,mask_image=uri(x['mask_path'])) for x in f['regions']]};cur=cindex[(f['stage'],f['frame'])];cm={x['zone']:x for x in cur['zones']}
   for rr in row['regions']:
    cc=cm[rr['zone']];rr['curve_image']=curi(cc['curve_path']);rr['curve_score_status']=cc['score_status']
   if cur.get('gray_render_provenance') is not None:
    row['model_image']=curi(dir+'/model-gray-exact.png');row['canny_image']=curi(dir+'/raw-gray-comparison.png');row['exact_gray']=True
   if skin is not None and f['stage']==2:
    newer=si.get(f['frame'])
    row['skin_only']=True;row['skin_pending']=not bool(newer)
    if newer:
     row['model_image']=skin_uri(newer['model']);row['canny_image']=skin_uri(newer['comparison'])
     ix={x['zone']:x for x in newer['regions']}
     for rr in row['regions']:
      sr=ix[rr['zone']];rr['mask_image']=skin_uri(sr['mask']);rr['curve_image']=skin_uri(sr['curve']);rr['score']=None;rr['curve_score_status']='pending_source_visibility';rr['source_frame_eligible']=False
    else:
     row['model_image']=None;row['canny_image']=None
     for rr in row['regions']:rr['score']=None;rr['curve_image']=None;rr['source_frame_eligible']=False
   frames.append(row)
  s=p['stage_data'][2];l=p['stage_data'][3]
  return {'embedded':embedded,'skin_mode':skin is not None,'editor_enabled':source is not None,'status':status(),'zones':zones['zones'],'frames':frames,'mesh':p['mesh'],'uv':s['uv'],'material_preview':s.get('material_preview'),'texture':s['texture'],'lighting':l['lighting'],'preview_pose':l.get('preview_pose'),'source_canny_policy':e['canny']}
 def html(embedded):
  return Path(__file__).with_name('template_checkzone.html').read_text(encoding='utf-8').replace('__CHECKZONE_DATA__',canonical(payload(embedded)).decode('utf-8').replace('<','\\u003c'))
 ro=ToolAnnotations(readOnlyHint=True,destructiveHint=False,openWorldHint=False)
 rw=ToolAnnotations(readOnlyHint=False,destructiveHint=False,openWorldHint=False)
 @m.resource(URI,name='FaceFit 三维 Check Zone（新基准）',mime_type='text/html;profile=mcp-app',meta={'ui':{'prefersBorder':False}})
 def checkzone_app()->str:return html(True)
 @m.tool(meta={'ui':{'resourceUri':URI,'visibility':['model','app']},'ui/resourceUri':URI},annotations=ro)
 def checkzone_open()->dict:
  """Inspect actual versioned 3D zones with pending human visibility; never approve."""
  return status()
 @m.tool(annotations=ro)
 def checkzone_evidence(stage:int,zone_id:str|None=None)->dict:
  """Legacy projection benchmark (not skin BaseColor v002). See checkzone_skin_evidence when configured."""
  if stage not in (2,3):raise ValueError('stage 2/3 only')
  z,e=load()
  if zone_id is not None and not any(x['id']==zone_id and x['stage']==stage for x in z['zones']):raise ValueError('unknown zone')
  return {**e,'frames':[dict(f,regions=[a for a in f['regions'] if zone_id is None or a['zone']==zone_id]) for f in e['frames'] if f['stage']==stage]}
 if skin is not None:
  @m.tool(annotations=ro)
  def checkzone_skin_evidence()->dict:
   """Stage two skin BaseColor only, separate immutable diagnostic benchmark, no approval."""
   d=skin_data()
   if d is None:return {'status':'pending_reprojected_skin_support','approval':False,'official_score':None}
   return d
 @m.tool(annotations=rw)
 def checkzone_record_feedback(zone_sha256:str,stage:int,zone_id:str,frame:int,decision:str,feedback:str='')->dict:
  """Record zone/frame feedback only. Explicit reviewer feedback never implies approval."""
  z,e=load()
  if zone_sha256!=e['zone_sha256'] or decision not in {'use','exclude','undecided'} or len(feedback)>1000:raise ValueError('invalid or stale feedback')
  if not any(f['frame']==frame and f['stage']==stage and any(a['zone']==zone_id for a in f['regions']) for f in e['frames']):raise ValueError('unknown frame or zone')
  rec={'schema':'FaceFit-checkzone-feedback-v1','zone_sha256':zone_sha256,'stage':stage,'zone_id':zone_id,'frame':frame,'decision':decision,'feedback':feedback,'timestamp':datetime.now(timezone.utc).isoformat(),'approval':False}
  q=zroot/'feedback';q.mkdir(exist_ok=True);f=q/(uuid4().hex+'.json');f.write_bytes(canonical(rec));return {'file':f.relative_to(zroot).as_posix(),'approval':False}
 @m.tool(annotations=ro)
 def checkzone_curve_evidence(stage:int,zone_id:str|None=None)->dict:
  """Separate auxiliary curve evidence; raw Canny scores and old benchmark unchanged."""
  if stage not in (2,3):raise ValueError('stage 2/3 only')
  d=curve_data();return {**d,'frames':[dict(f,zones=[a for a in f['zones'] if zone_id is None or a['zone']==zone_id]) for f in d['frames'] if f['stage']==stage]}
 if source:
  import hashlib,re
  from .zone_edit import create
  from .checkzone_projection import project_draft
  drafts=root/'checkzone-drafts';drafts.mkdir(exist_ok=True)
  def ensure_source():
   if filehash(source)!=original_state[4]['source_manifest_sha256']:raise ValueError('source frame lock changed')
  def safe_draft(id):
   if not re.fullmatch(r'draft-[0-9a-f]{16}',id):raise ValueError('invalid draft ID')
   q=(drafts/id).resolve(strict=True)
   if not q.is_relative_to(drafts):raise ValueError('draft outside workspace')
   return q
  @m.tool(annotations=rw)
  def checkzone_edit_surface(request:dict,confirmed:bool=False)->dict:
   """Validate 3D region quantity/radius request; explicit confirmation creates independent draft only."""
   ensure_source();load();id='draft-'+hashlib.sha256(canonical(request)).hexdigest()[:16]
   result=create(zpath('zone-definition.json'),geometry,request,drafts/id,confirmed);result['draft_id']=id
   if confirmed:result['path']=(drafts/id/'zone-definition.json').relative_to(root).as_posix()
   return result
  @m.tool(annotations=rw)
  def checkzone_reproject_edit(draft_id:str)->dict:
   """Reproject original selected frames from hash-verified source manifest and open new unapproved view."""
   nonlocal zroot,croot,integrity,integrity_hash,ledger
   ensure_source();load();q=safe_draft(draft_id);definition=q/'zone-definition.json';record=json.loads(definition.read_bytes())
   if record.get('parent_zone_sha256')!=filehash(zpath('zone-definition.json')):raise ValueError('draft parent version differs')
   c=q/'curves';e=project_draft(root,geometry,definition,source,q,c)
   def hashes(base,exclude=()):
    return {x.relative_to(base).as_posix():filehash(x) for x in sorted(base.rglob('*')) if x.is_file() and not any(x.is_relative_to(v) for v in exclude)}
   new_lock={'schema':'FaceFit-checkzone-artifact-lock-v1','production_manifest_sha256':filehash(pm),'source_manifest_sha256':filehash(source),'zone_files':hashes(q,[c]),'curve_files':hashes(c)}
   lk=q/'artifact-lock.json'
   with lk.open('x',encoding='utf-8') as f:json.dump(new_lock,f,separators=(',',':'),sort_keys=True)
   zroot,croot,integrity,integrity_hash,ledger=q,c,lk,filehash(lk),new_lock
   return {'draft_id':draft_id,'zone_sha256':e['zone_sha256'],'frames':len(e['frames']),'status':'REPROJECTED_PENDING_HUMAN','approved':False}
  @m.tool(annotations=ro)
  def checkzone_view_current()->dict:
   """Refresh actual current review payload after explicit draft projection."""
   return payload(True)
  @m.tool(annotations=rw)
  def checkzone_restore_base_view()->dict:
   """Return to the immutable initial review; retain created drafts."""
   nonlocal zroot,croot,integrity,integrity_hash,ledger
   zroot,croot,integrity,integrity_hash,ledger=original_state
   return status()
 @m.tool(annotations=rw)
 def checkzone_export_html(file:str)->dict:
  """Offline 3D review snapshot; no auto-refresh or candidate approval."""
  return Editor(root).write_new(file,html(False))
 return m
def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',required=True,type=Path);p.add_argument('--zone-dir',required=True,type=Path);p.add_argument('--curve-dir',required=True,type=Path);p.add_argument('--production-manifest',required=True);p.add_argument('--integrity-manifest',required=True);p.add_argument('--source-manifest');p.add_argument('--skin-manifest');p.add_argument('--skin-output');a=p.parse_args();register_checkzone(make_server(a.workspace),a.workspace,a.zone_dir,a.curve_dir,a.production_manifest,a.integrity_manifest,a.source_manifest,a.skin_manifest,a.skin_output).run()
if __name__=='__main__':main()
