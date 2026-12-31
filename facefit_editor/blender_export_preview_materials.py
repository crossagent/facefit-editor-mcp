"""Read actual local Blender materials for the native-mesh browser preview.

Preserves exact triangle ordering and actual Base Color/vertex color. Transparent
cornea is explicitly skipped; this is not a full Blender shader interpreter.
"""
import argparse,base64,hashlib,json,math,struct,sys
from pathlib import Path
import bpy


def linear_to_srgb(v):
    v=max(0.,min(1.,float(v)))
    return 12.92*v if v<=.0031308 else 1.055*v**(1/2.4)-.055


def export_materials(geometry_review, object_name, base_color, transparent_materials, output):
    g=json.loads(Path(geometry_review).read_text("utf-8-sig"))
    mv=g["mesh_viewer"];raw=base64.b64decode(mv["triangles"],validate=True);triangles=list(struct.iter_unpack("<HHH",raw))
    obj=bpy.data.objects.get(object_name)
    if not obj or obj.type!="MESH" or len(obj.data.vertices)!=mv["vertex_count"]:
        raise ValueError("actual native mesh object required")
    mesh=obj.data;mesh.calc_loop_triangles()
    expected_hash=hashlib.sha256(Path(base_color).read_bytes()).hexdigest()
    if not transparent_materials<=set(m.name for m in mesh.materials):
        raise ValueError("unknown explicit transparent material")
    def classifier(material):
        if material.name in transparent_materials:
            if not material.node_tree or not any(n.type=="BSDF_TRANSPARENT" for n in material.node_tree.nodes):
                raise ValueError("explicit transparent material does not contain transparency")
            return "discard",None
        node=next((n for n in material.node_tree.nodes if n.type=="BSDF_PRINCIPLED"),None) if material.node_tree else None
        if node is None:
            raise ValueError("unsupported material: "+material.name)
        bc=node.inputs["Base Color"]
        if not bc.is_linked:
            return "solid",tuple(linear_to_srgb(v) for v in bc.default_value[:3])
        src=bc.links[0].from_node
        if src.type=="TEX_IMAGE" and src.image:
            image=src.image
            payload=bytes(image.packed_file.data) if image.packed_file else Path(bpy.path.abspath(image.filepath)).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=expected_hash:
                raise ValueError("linked skin Base Color differs from candidate's exact texture")
            return "texture",None
        if src.type=="VERTEX_COLOR":
            attr=mesh.color_attributes.get(src.layer_name)
            if attr is None or attr.domain not in ("POINT","CORNER"):
                raise ValueError("unsupported vertex color attribute")
            return "vertex",attr
        raise ValueError("unsupported Base Color graph: "+material.name)

    groups=[classifier(m) for m in mesh.materials]
    table={};counts={}
    for tri in mesh.loop_triangles:
        key=tuple(sorted(tri.vertices))
        if len(set(key))!=3 or key in table:raise ValueError("ambiguous triangle")
        mode,data=groups[tri.material_index]
        colors={}
        for vid,loop in zip(tri.vertices,tri.loops):
            if mode=="texture":v=(1.,1.,1.,0.)
            elif mode=="discard":v=(0.,0.,0.,2.)
            elif mode=="solid":v=(*data,1.)
            else:
                attr=data;n=vid if attr.domain=="POINT" else loop
                v=(*tuple(data.data[n].color_srgb[:3]),1.)
            if not all(math.isfinite(x) for x in v):raise ValueError("invalid material color")
            colors[vid]=v
        table[key]=colors;counts[mode]=counts.get(mode,0)+1
    if len(table)!=len(triangles):raise ValueError("actual material triangle count mismatch")
    corners=[]
    for tri in triangles:
        row=table.pop(tuple(sorted(tri)),None)
        if row is None:raise ValueError("frozen actual topology mismatch")
        for vid in tri:corners.extend(row[vid])
    doc={"schema":"FaceFit-preview-materials-v1","triangles_sha256":hashlib.sha256(raw).hexdigest(),"base_color_sha256":expected_hash,
         "corners_f32le":base64.b64encode(struct.pack("<"+"f"*len(corners),*corners)).decode(),
         "triangle_counts":counts,"note":"actual Blender Base Color texture, vertex/solid sRGB pigment; explicitly transparent shells omitted from browser approximation"}
    with Path(output).open("x",encoding="utf8") as f:json.dump(doc,f,separators=(",",":"),ensure_ascii=False)
    print("FaceFit material preview",counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--geometry-review",required=True,type=Path);p.add_argument("--object-name",required=True)
    p.add_argument("--base-color",required=True,type=Path);p.add_argument("--transparent-material",action="append",default=[])
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    export_materials(a.geometry_review,a.object_name,a.base_color,set(a.transparent_material),a.output)
