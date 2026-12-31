"""No private fixtures: immutable draft, bounds, cancellation, synthetic projection."""
import tempfile, unittest,json
from pathlib import Path
import numpy as np
from production_fixture import production_fixture
from facefit_editor.checkzones import read_geometry,canonical,filehash
from facefit_editor.zone_edit import create
class TestZoneEdit(unittest.TestCase):
 def test_cancel_and_confirm(self):
  with tempfile.TemporaryDirectory() as x:
   r=Path(x);production_fixture(r);g=r/'geometry.json';d,v,t,h=read_geometry(g)
   z={'schema':'FaceFit-3d-check-zone-v1','version':'base','geometry_sha256':filehash(g),'topology_sha256':h,'metadata':{},'vertex_count':len(v),'triangle_count':len(t),'zones':[{'id':'synthetic','stage':2,'seed_vertex_ids':[50],'pad_display_units':.05,'triangle_ids':[1,2],'vertex_ids':np.unique(t[[1,2]]).tolist()},{'id':'other','stage':2,'seed_vertex_ids':[54],'pad_display_units':.05,'triangle_ids':[3],'vertex_ids':np.unique(t[[3]]).tolist()}]}
   base=r/'base-zones.json';base.write_bytes(canonical(z));a=filehash(base);req={'schema':'FaceFit-checkzone-edit-request-v1','base_zone_sha256':a,'stage':2,'enabled_zone_ids':['synthetic'],'size_multipliers':{'synthetic':1.1}}
   out=r/'draft';self.assertEqual(create(base,g,req,out,False)['status'],'preview_only');self.assertFalse(out.exists())
   q=create(base,g,req,out,True);self.assertFalse(q['approved']);self.assertEqual(filehash(base),a);new=json.loads((out/'zone-definition.json').read_bytes());self.assertEqual(len(new['zones']),1);self.assertEqual(new['parent_zone_sha256'],a)
   req['size_multipliers']['synthetic']=3
   with self.assertRaises(ValueError):create(base,g,req,r/'invalid',True)
   self.assertFalse((r/'invalid').exists())
if __name__=='__main__':unittest.main()
