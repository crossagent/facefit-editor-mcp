"""Synthetic skin-only Canny controls; no private assets."""
import asyncio,hashlib,json,sys,unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from facefit_editor.skin_edges import (
    masked_canny,
    masked_lab_dizenzo_canny,
    compare_images,
    compare_aligned_skin,
    score_aligned_zones,
    generate,
    VERSION,
)
from facefit_editor.checkzones import filehash,read_geometry,build_zones_from_anchors,project_check_zones
from facefit_editor.editor_server import Editor
from facefit_editor.production import ProductionReview
from facefit_editor.humanoit_backend import build_stage2_check_zones,publish_humanoit_candidate
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client
from production_fixture import production_fixture,png

class TestSkinEdges(unittest.TestCase):
 def test_hole_background_and_true_line(self):
  y,x=np.mgrid[:96,:96];valid=(x-48)**2+(y-48)**2>14**2
  g=np.full(valid.shape,128,np.uint8)
  for c in (0,255):
   g[~valid]=c;edges,_=masked_canny(g,valid);self.assertEqual(int(edges.sum()),0)
  g[(x>=32)&(x<=35)&(y>=16)&(y<=68)&valid]=60
  edges,_=masked_canny(g,valid);self.assertGreater(int(edges.sum()),25);self.assertFalse(edges[~valid].any())
 def test_same_support_candidate_alpha_immutable(self):
  s=np.ones((96,96),bool);s[40:50,40:50]=False;c=s.copy();src=np.full((96,96,3),128,np.uint8)
  r=np.dstack([src,c.astype('uint8')*255]);a,b,v,g=compare_images(src,r,s,c);self.assertFalse((a|b).any())
  r[:,:,:3]=33;r[20:24,:,:3]=230;a,b,v2,g2=compare_images(src,r,s,c)
  np.testing.assert_array_equal(v,v2);np.testing.assert_array_equal(g,g2)
  r[55,55,3]=0
  with self.assertRaisesRegex(ValueError,'coverage'):compare_images(src,r,s,c)
 def test_versioned_generation_pending_and_reject_mix(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);z=root/'zone';z.mkdir()
   def dump(p,x):p.write_text(json.dumps(x),encoding='utf-8')
   def png(p,x):Image.fromarray(x).save(p);return {'path':p.relative_to(root).as_posix(),'sha256':filehash(p)}
   a=np.full((96,96,3),128,np.uint8);mask=np.ones((96,96),np.uint8)*255;mask[40:50,40:50]=0
   render=np.dstack([a,mask]);source=png(root/'source.png',a);rr=png(root/'render.png',render);vis=png(root/'mask.png',mask)
   png(z/'region.png',np.ones_like(mask)*255);dump(z/'zone-definition.json',{'geometry_sha256':'g'});zsha=filehash(z/'zone-definition.json')
   dump(z/'projection-evidence.json',{'zone_sha256':zsha,'benchmark':'old','frames':[{'stage':2,'frame':1,'source_sha256':source['sha256'],'source_crop_xyxy':[0,0,96,96],'pose':{'pose_sha256':'p'},'regions':[{'zone':'test','mask_path':'region.png'}]}]})
   m={'schema':VERSION+'-input','zone_sha256':zsha,'geometry_sha256':'g','projection_sha256':filehash(z/'projection-evidence.json'),'frames':[{'frame':1,'pose_sha256':'p','source':source,'render':rr,'input_crop_xyxy':[0,0,96,96],'render_mode':'skin_basecolor_emission_rgba','support_origin':'frozen_material_role_visibility','visible_skin':vis,'frozen_coverage':vis}]};dump(root/'input.json',m)
   old=filehash(z/'projection-evidence.json');out=generate(root,root/'input.json',z,root/'out')
   self.assertIsNone(out['official_score']);self.assertFalse(out['approval']);self.assertNotEqual(out['benchmark'],'old');self.assertEqual(old,filehash(z/'projection-evidence.json'))
   with self.assertRaisesRegex(ValueError,'immutable'):generate(root,root/'input.json',z,root/'out')
   m['zone_sha256']='other';dump(root/'input2.json',m)
   with self.assertRaisesRegex(ValueError,'identity mismatch'):generate(root,root/'input2.json',z,root/'out2')
def new_backend_fixture(root):
 """Two Stage 2 regions on the new Humanoit review contract, plus untouched Stage 3."""
 manifest=production_fixture(root)
 z=root/'zone';c=root/'curve';z.mkdir();c.mkdir()
 g,vertices,tri,topo=read_geometry(root/'geometry.json')
 assert g['backend']=='humanoit' and 'views' in g and 'images' not in g
 def dump(p,x):p.write_text(json.dumps(x),encoding='utf-8')
 def ref(p):return {'path':p.relative_to(root).as_posix(),'sha256':filehash(p)}
 def save(p,a):Image.fromarray(a).save(p);return ref(p)
 zones={'schema':'FaceFit-3d-check-zone-v1','version':'synthetic-humanoit','geometry_sha256':filehash(root/'geometry.json'),'topology_sha256':topo,'vertex_count':len(vertices),'triangle_count':len(tri),'zones':[{'id':'brow-left','stage':2,'triangle_ids':[230,231]},{'id':'lips','stage':2,'triangle_ids':[540,541]},{'id':'nose-lighting','stage':3,'triangle_ids':[800,801]}]}
 dump(z/'zone-definition.json',zones);sha=filehash(z/'zone-definition.json')
 shape=(112,92);a=np.full((*shape,3),128,np.uint8);coverage=np.full(shape,255,np.uint8);coverage[15:30,38:50]=0
 a[15:30,38:50]=0;a[35:38,15:43]=60;a[70:74,35:64]=60
 source=save(root/'source.png',a);render=save(root/'skin.png',np.dstack([a,coverage]));visible=save(root/'visible.png',coverage)
 frames=[];cf=[]
 for stage,ids in ((2,['brow-left','lips']),(3,['nose-lighting'])):
  d=z/f'view-{stage}';e=c/d.name;d.mkdir();e.mkdir()
  (d/'original.png').write_bytes((root/'source.png').read_bytes())
  for name in ['canny-zones','model']:(d/f'{name}.png').write_bytes(png())
  row={'stage':stage,'frame':stage,'dir':d.name,'pose':{'pose_sha256':'synthetic-pose','max_landmark_reprojection_px':0},'source_sha256':source['sha256'],'source_crop_xyxy':[0,0,92,112],'regions':[]}
  crow={'stage':stage,'frame':stage,'gray_render_provenance':None,'zones':[]}
  for j,name in enumerate(ids):
   mask=np.zeros(shape,np.uint8);mask[10+j*50:55+j*50,5:85]=255
   save(d/(name+'-mask.png'),mask)
   (e/(name+'-curve.png')).write_bytes(png())
   row['regions'].append({'zone':name,'mask_path':f'{d.name}/{name}-mask.png','source_frame_eligible':True,'score':{'f1':0.5}})
   crow['zones'].append({'zone':name,'curve_path':f'{d.name}/{name}-curve.png','score_status':'synthetic'})
  frames.append(row);cf.append(crow)
 dump(z/'projection-evidence.json',{'zone_sha256':sha,'benchmark':'synthetic-legacy','canny':{'mode':'lab_dizenzo_bilateral'},'frames':frames})
 dump(c/'curve-evidence.json',{'zone_sha256':sha,'core_evidence_sha256':filehash(z/'projection-evidence.json'),'frames':cf})
 def hashes(d):return {p.relative_to(d).as_posix():filehash(p) for p in d.rglob('*') if p.is_file()}
 dump(root/'integrity.json',{'schema':'FaceFit-checkzone-artifact-lock-v1','production_manifest_sha256':filehash(root/manifest),'zone_files':hashes(z),'curve_files':hashes(c)})
 dump(root/'skin-input.json',{'schema':VERSION+'-input','zone_sha256':sha,'projection_sha256':filehash(z/'projection-evidence.json'),'geometry_sha256':zones['geometry_sha256'],'frames':[{'frame':2,'pose_sha256':'synthetic-pose','source':source,'render':render,'input_crop_xyxy':[0,0,92,112],'render_mode':'skin_basecolor_emission_rgba','support_origin':'frozen_material_role_visibility','visible_skin':visible,'frozen_coverage':visible}]})
 return manifest

class TestNewBackendIntegration(unittest.TestCase):
 def test_stdio_skin_evidence_with_new_humanoit_fixture(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);manifest=new_backend_fixture(root);before=filehash(root/'zone/projection-evidence.json')
   async def run():
    args=['-m','facefit_editor.checkzone','--workspace',str(root),'--zone-dir',str(root/'zone'),'--curve-dir',str(root/'curve'),'--production-manifest',manifest,'--integrity-manifest','integrity.json']
    async with stdio_client(StdioServerParameters(command=sys.executable,args=args)) as (r,w):
     async with ClientSession(r,w) as m:
      await m.initialize();base={t.name for t in (await m.list_tools()).tools};old=await m.call_tool('checkzone_evidence',{'stage':3});self.assertFalse(old.isError)
    async with stdio_client(StdioServerParameters(command=sys.executable,args=args+['--skin-manifest','skin-input.json','--skin-output','skin-evidence'])) as (r,w):
     async with ClientSession(r,w) as m:
      await m.initialize();new={t.name for t in (await m.list_tools()).tools};self.assertEqual(new-base,{'checkzone_skin_evidence'});self.assertEqual(base-new,set())
      result=await m.call_tool('checkzone_skin_evidence',{});self.assertFalse(result.isError)
      data=result.structuredContent or json.loads(result.content[0].text)
      self.assertEqual([r['zone'] for r in data['frames'][0]['regions']],['brow-left','lips']);self.assertIsNone(data['official_score']);self.assertFalse(data['approval'])
      same=await m.call_tool('checkzone_evidence',{'stage':3});self.assertEqual(same.structuredContent,old.structuredContent)
      result=await m.read_resource('ui://facefit-check-zone/review.html');self.assertIn('Blender 皮肤 BaseColor（无光）',result.contents[0].text)
      result=await m.call_tool('checkzone_export_html',{'file':'review.html'});self.assertFalse(result.isError);self.assertTrue((root/'review.html').exists())
      self.assertEqual(filehash(root/'zone/projection-evidence.json'),before)
      rpath=root/'skin-evidence'/data['frames'][0]['model']['path'];rpath.write_bytes(b'tampered')
      result=await m.call_tool('checkzone_skin_evidence',{});self.assertTrue(result.isError)
   asyncio.run(run())

 def test_masked_lab_dizenzo_hole_invariance_and_equiluminant_lip(self):
  y,x=np.mgrid[:96,:96];valid=(x-48)**2+(y-48)**2>14**2
  skin=np.full((96,96,3),[195,168,155],np.uint8)
  # Hole with 0 vs 255 must produce 0 edges and bit-identical outputs
  a0=skin.copy();a0[~valid]=0
  a1=skin.copy();a1[~valid]=255
  e0,g0=masked_lab_dizenzo_canny(a0,valid)
  e1,g1=masked_lab_dizenzo_canny(a1,valid)
  self.assertEqual(int(e0.sum()),0)
  np.testing.assert_array_equal(e0,e1)
  np.testing.assert_array_equal(g0,g1)
  # Equiluminant crimson-pink lip patch inside valid skin: grayscale misses, masked Lab Di Zenzo catches cleanly
  lip=skin.copy();lip[60:82,20:44]=[238,142,148];lip[~valid]=0
  eg,_=masked_canny(np.mean(lip,axis=2).astype(np.uint8),valid)
  el,gl=masked_lab_dizenzo_canny(lip,valid)
  self.assertEqual(int(eg.sum()),0)
  self.assertGreater(int(el.sum()),40)
  self.assertFalse(el[~valid].any())
  np.testing.assert_array_equal(g0,gl)

 def test_stage2_integrated_check_zones_and_ear_abstention(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);manifest=production_fixture(root)
   m=json.loads((root/manifest).read_text(encoding='utf-8'))
   g,verts,tris,topo=read_geometry(root/m['geometry_review']['path'])
   cz_def=build_zones_from_anchors(verts,tris,{
    'lips':{'stage':2,'points_xyz':verts[:1],'radius':0.8,'label':'唇'},
    'ear-left':{'stage':2,'points_xyz':verts[-1:],'radius':0.8,'label':'左耳'},
   },geometry_sha256=m['geometry_review']['sha256'])
   self.assertEqual(len(cz_def['zones']),2)
   # Build synthetic aligned skin RGB + RGBA with a hole & equiluminant lip block
   H,W=96,96
   y,x=np.mgrid[:H,:W];cov=(x-48)**2+(y-48)**2>12**2
   orig=np.full((H,W,3),[195,168,155],np.uint8);orig[56:80,24:64]=[238,142,148]
   ren_rgb=orig.copy();ren_rgb[~cov]=0
   skin_rgba=np.dstack([ren_rgb,cov.astype(np.uint8)*255])
   zmasks={'lips':(y>=48)&(x>=16)&(x<76),'ear-left':(y<40)&(x<40)}
   s2=json.loads((root/m['stage2']['path']).read_text(encoding='utf-8'))
   views_skin=[{'id':v['id'],'original_rgb':orig,'skin_rgba':skin_rgba,'visible_skin':cov,'frozen_coverage':cov,'zone_masks':zmasks} for v in s2['views']]
   cz_ref,diag=build_stage2_check_zones(root,run_id='run1',version='v2',triangles_sha256=topo,zones_def=cz_def['zones'],views_skin=views_skin)
   self.assertIsNone(diag['official_score']);self.assertFalse(diag['approval'])
   self.assertEqual(diag['per_zone_macro']['ear-left']['status'],'pending_occlusion')
   self.assertIsNone(diag['per_zone_macro']['ear-left']['f1'])
   self.assertGreater(diag['per_zone_macro']['lips']['f1'],0.95)
   # Attach to Stage 2 manifest and verify ProductionReview opens, renders, and rejects tampering
   s2['version']='v2';s2['check_zones']=cz_ref
   s2_path=root/'stage2-cz.json';s2_path.write_bytes(json.dumps(s2,separators=(',',':'),sort_keys=True).encode('utf-8'))
   m['version']='v2';m['stage2']={'path':'stage2-cz.json','sha256':filehash(s2_path)}
   m.pop('stage3',None)
   m_path=root/'manifest-cz.json';m_path.write_bytes(json.dumps(m,separators=(',',':'),sort_keys=True).encode('utf-8'))
   pr=ProductionReview(Editor(root))
   pr.open('manifest-cz.json')
   payload=pr.payload(False)
   self.assertIn('check_zones',payload['stage_data'][2])
   self.assertIn('对齐皮肤 Canny',pr.html())
   # Tampering with a zone mask must fail integrity
   bad_mask=root/json.loads((root/cz_ref['path']).read_text(encoding='utf-8'))['views'][0]['regions'][0]['mask']['path']
   bad_mask.write_bytes(b'tampered')
   with self.assertRaises(ValueError):pr.status()

if __name__=='__main__':unittest.main()
