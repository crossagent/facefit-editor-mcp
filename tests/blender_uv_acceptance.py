"""Actual Blender UV export acceptance using a synthetic 4-vertex mesh only."""
import base64
import importlib.util
import json
import struct
import sys
import tempfile
from pathlib import Path
import bpy

root=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("facefit_uv",root/"facefit_editor/blender_export_uv.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

mesh=bpy.data.meshes.new("FaceFit synthetic UV mesh")
mesh.from_pydata([(0,0,0),(1,0,0),(1,1,0),(0,1,0)],[],[(2,1,0),(0,3,2)])
mesh.update();obj=bpy.data.objects.new("FaceFit synthetic object",mesh);bpy.context.collection.objects.link(obj)
uv=mesh.uv_layers.new(name="actual-test-uv")
reference=[(0.,0.),(1.,0.),(1.,1.),(0.,1.)]
for loop in mesh.loops:uv.data[loop.index].uv=reference[loop.vertex_index]
with tempfile.TemporaryDirectory() as temp:
    temp=Path(temp);geo=temp/"geometry.json";out=temp/"uv.json"
    idx=[0,1,2,0,2,3] # Native order differs from actual Blender loop winding.
    geo.write_text(json.dumps({"mesh_viewer":{"vertex_count":4,"triangle_count":2,
        "triangles":base64.b64encode(struct.pack("<6H",*idx)).decode()}}),encoding="utf8")
    module.export_uv(geo,obj.name,uv.name,out)
    result=json.loads(out.read_text("utf8"));actual=list(struct.unpack("<12f",base64.b64decode(result["uv_f32le"])))
    expected=[value for i in idx for value in reference[i]]
    assert actual==expected,(actual,expected)
    bad=temp/"bad.json"
    x=json.loads(geo.read_text("utf8"));x["mesh_viewer"]["triangles"]=base64.b64encode(struct.pack("<6H",0,1,3,0,2,3)).decode();bad.write_text(json.dumps(x))
    try:module.export_uv(bad,obj.name,uv.name,temp/"bad-uv.json")
    except ValueError:pass
    else:raise AssertionError("non-matching Blender topology accepted")
    print("BLENDER_UV_ACCEPTANCE_PASS exact corner UVs reordered, mismatched topology rejected; synthetic fixture only")
