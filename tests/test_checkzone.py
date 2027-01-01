"""Synthetic-only coverage for 3D zone and curve review transport."""
import asyncio,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from facefit_editor.checkzones import raster_triangle_ids,project_frame,read_geometry,filehash
from facefit_editor.checkzone_projection import extract_edges,validate_canny_policy,DEFAULT_LAB_DIZENZO_POLICY
from facefit_editor.edge_curve import extract,aggregate_auxiliary
from facefit_editor.checkzone import register_checkzone
from facefit_editor.editor_server import make_server
from production_fixture import production_fixture,png

class TestCheckZone(unittest.TestCase):
 def test_canny_policies_gray_and_lab_dizenzo(self):
  # Equiluminant chromatic boundary (lip-like crimson-pink block on warm skin-like background)
  img=np.full((64,64,3),[195,168,155],np.uint8)
  img[20:44,20:44]=[238,142,148]
  gray_policy={'thresholds':[30,78],'gaussian':[5,5,1.2],'radius_px':3}
  eg=extract_edges(img,gray_policy)
  el=extract_edges(img,DEFAULT_LAB_DIZENZO_POLICY)
  self.assertEqual(eg.shape,(64,64));self.assertEqual(el.shape,(64,64))
  self.assertEqual(int(eg.sum()),0)
  self.assertGreater(int(el.sum()),40)
  np.testing.assert_array_equal(el,extract_edges(img,DEFAULT_LAB_DIZENZO_POLICY))
  with self.assertRaises(ValueError):validate_canny_policy({**DEFAULT_LAB_DIZENZO_POLICY,'mode':'unknown'})
  with self.assertRaises(ValueError):validate_canny_policy({**DEFAULT_LAB_DIZENZO_POLICY,'lab_weights':[0.0,0.0,0.0]})
 def test_true_depth_and_projection(self):
  v=np.array([[0.,0.,1.],[4,0,1],[0,4,1],[0,0,2],[8,0,2],[0,8,2]])
  q,z=project_frame(v,np.eye(3),np.eye(4));ids,_=raster_triangle_ids(q,z,np.array([[3,4,5],[0,1,2]]),5,5)
  self.assertEqual(ids[1,1],1);self.assertEqual(ids[4,4],-1)
 def test_curve_does_not_join_fragments(self):
  x=np.zeros((20,20),np.uint8);x[5,2:7]=1;x[5,10:15]=1
  a=extract(x,diagonal_policy='orthogonal_bridge');self.assertEqual(len(a['chains']),2)
  self.assertEqual(a['raw_pixel_count'],10);self.assertEqual(aggregate_auxiliary(a,a)['f1'],1)
  self.assertEqual(a['raw_mask_sha256'],hashlib.sha256(x.tobytes()).hexdigest())
  for c in a['chains']:
   u=np.array(c['raw_curve_xy']);w=np.array(c['curve_xy']);np.testing.assert_allclose(u[[0,-1]],w[[0,-1]])
 def test_mcp_tools_and_artifact_lock(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);manifest=production_fixture(root);z=root/'zone';c=root/'curve';z.mkdir();c.mkdir()
   g,vertices,tri,topo=read_geometry(root/'geometry.json')
   zones={'schema':'FaceFit-3d-check-zone-v1','version':'synthetic-v1','geometry_sha256':filehash(root/'geometry.json'),'topology_sha256':topo,'vertex_count':len(vertices),'triangle_count':len(tri),'zones':[{'id':'synthetic-a','stage':2,'triangle_ids':[0,1]},{'id':'synthetic-b','stage':3,'triangle_ids':[2,3]}]}
   def dump(p,d):p.write_text(json.dumps(d))
   dump(z/'zone-definition.json',zones)
   frames=[]
   for stage,name in [(2,'synthetic-a'),(3,'synthetic-b')]:
    d=z/f'view-{stage}';d.mkdir()
    for n in ['original','canny-zones','model','mask']:(d/f'{n}.png').write_bytes(png())
    frames.append({'stage':stage,'frame':stage,'dir':d.name,'pose':{'max_landmark_reprojection_px':0},'regions':[{'zone':name,'mask_path':f'{d.name}/mask.png','source_frame_eligible':True,'score':None}]})
   e={'zone_sha256':filehash(z/'zone-definition.json'),'benchmark':'synthetic','canny':{},'frames':frames};dump(z/'projection-evidence.json',e)
   cf=[]
   for f in frames:
    d=c/f['dir'];d.mkdir();(d/'curve.png').write_bytes(png());cf.append({'stage':f['stage'],'frame':f['frame'],'gray_render_provenance':None,'zones':[{'zone':f['regions'][0]['zone'],'curve_path':f"{d.name}/curve.png",'score_status':'synthetic'}]})
   dump(c/'curve-evidence.json',{'zone_sha256':e['zone_sha256'],'core_evidence_sha256':filehash(z/'projection-evidence.json'),'frames':cf})
   def hashes(d):return {p.relative_to(d).as_posix():filehash(p) for p in d.rglob('*') if p.is_file()}
   dump(root/'integrity.json',{'schema':'FaceFit-checkzone-artifact-lock-v1','production_manifest_sha256':filehash(root/manifest),'zone_files':hashes(z),'curve_files':hashes(c)})
   m=register_checkzone(make_server(root),root,z,c,manifest,'integrity.json')
   async def check():
    tools=await m.list_tools();self.assertEqual(len(tools),15)
    resource=await m.read_resource('ui://facefit-check-zone/review.html');self.assertTrue('拟合曲线（辅助）' in resource[0].content)
    (z/'view-2/mask.png').write_bytes(b'tampered')
    with self.assertRaises(Exception):await m.read_resource('ui://facefit-check-zone/review.html')
   asyncio.run(check())
if __name__=='__main__':unittest.main()
