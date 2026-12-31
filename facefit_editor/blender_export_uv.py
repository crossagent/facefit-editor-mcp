"""Export the actual Blender loop UVs in the frozen native geometry review's triangle order.

Run with Blender's Python (background mode). Never saves or changes the opened .blend.
The object must preserve native vertex indices and exactly the frozen triangle topology.
"""
import argparse
import base64
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import bpy


def export_uv(geometry_review, object_name, uv_layer, output):
    geo=json.loads(Path(geometry_review).read_text("utf-8-sig"))
    mv=geo["mesh_viewer"]
    raw=base64.b64decode(mv["triangles"],validate=True)
    expected=list(struct.iter_unpack("<HHH",raw))
    if len(expected)!=mv["triangle_count"]:
        raise ValueError("invalid native triangle index bytes")
    obj=bpy.data.objects.get(object_name)
    if obj is None or obj.type!="MESH":
        raise ValueError("explicit actual mesh object name is required")
    mesh=obj.data
    if len(mesh.vertices)!=mv["vertex_count"]:
        raise ValueError("vertex count differs from frozen native geometry")
    layer=mesh.uv_layers.get(uv_layer) if uv_layer else mesh.uv_layers.active
    if layer is None:
        raise ValueError("mesh has no selected UV layer")
    mesh.calc_loop_triangles()
    table={}
    for tri in mesh.loop_triangles:
        key=tuple(sorted(tri.vertices))
        if len(set(key))!=3 or key in table:
            raise ValueError("ambiguous or degenerate triangle in Blender mesh")
        table[key]={vert:tuple(layer.data[loop].uv) for vert,loop in zip(tri.vertices,tri.loops)}
    if len(table)!=len(expected):
        raise ValueError("Blender triangulation count differs from native triangle topology")
    corners=[]
    for tri in expected:
        row=table.pop(tuple(sorted(tri)),None)
        if row is None:
            raise ValueError("Blender triangle topology differs from native geometry")
        for vertex in tri:
            coords=row[vertex]
            if len(coords)!=2 or not all(math.isfinite(x) for x in coords):
                raise ValueError("invalid UV")
            corners.extend(coords)
    if table:
        raise ValueError("extra Blender triangles")
    doc={"schema":"FaceFit-uv-corners-v1","triangles_sha256":hashlib.sha256(raw).hexdigest(),
         "uv_f32le":base64.b64encode(struct.pack("<"+"f"*len(corners),*corners)).decode(),
         "note":"actual selected Blender object's loop UVs, reordered by identical native vertex triangle IDs"}
    with Path(output).open("x",encoding="utf8") as f:
        json.dump(doc,f,separators=(",",":"),ensure_ascii=False)
    print("FaceFit UV export: %d triangles, %d corner UVs"%(len(expected),len(corners)//2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-review",required=True,type=Path)
    parser.add_argument("--object-name",required=True)
    parser.add_argument("--uv-layer")
    parser.add_argument("--output",required=True,type=Path)
    a=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    export_uv(a.geometry_review,a.object_name,a.uv_layer,a.output)


if __name__=="__main__":
    main()
