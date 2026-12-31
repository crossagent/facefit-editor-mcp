"""Public-safe synthetic candidate; no private faces or production evidence."""
import base64
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

from test_editor_server import fixture


def artifact(root, name, value):
    p = root / name
    raw = value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode("utf8")
    p.write_bytes(raw)
    return {"path":name,"sha256":hashlib.sha256(raw).hexdigest()}


def png(w=92,h=112,style=0):
    """Small RGB synthetic visual fixture; not a real photo or Blender evidence."""
    def chunk(k,d):
        return struct.pack(">I",len(d))+k+d+struct.pack(">I",zlib.crc32(k+d)&0xffffffff)
    data=bytearray()
    for y in range(h):
        data.append(0)
        for x in range(w):
            u=x/w; v=y/h
            if style==1:
                c=(244,145,99) if .3<u<.72 else (99,177,226)
            elif style==2:
                c=(60,228,190) if abs(u-.5)<.03 or abs(v-.5)<.03 else (15,22,30)
            else:
                c=(100+int(115*u),70+int(105*v),130+int(90*(1-u)))
            data.extend(c)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">2I5B",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(bytes(data)))+chunk(b"IEND",b"")


def encoded(values,fmt):
    return base64.b64encode(struct.pack("<"+fmt*len(values),*values)).decode()


def production_fixture(root:Path,version="v1",stage2=True,stage3=True):
    root.mkdir(parents=True,exist_ok=True)
    d=fixture()
    # Valid counts with a small, nondegenerate synthetic UV sphere followed by degenerate padding.
    verts=[];normals=[]; uvs=[]; indices=[]
    nr,nc=24,48
    for r in range(nr+1):
        for c in range(nc+1):
            phi=math.pi*r/nr;theta=2*math.pi*c/nc
            xx=math.sin(phi)*math.sin(theta); yy=math.cos(phi); zz=math.sin(phi)*math.cos(theta)
            verts.extend([xx*.56,yy*.76,zz*.53]);normals.extend([xx,yy,zz]);uvs.append((c/nc,1-r/nr))
    for r in range(nr):
        for c in range(nc):
            a=r*(nc+1)+c;b=a+1; e=(r+1)*(nc+1)+c;f=e+1
            indices.extend([a,e,b,b,e,f])
    remaining=17821-len(verts)//3;verts.extend([0.]*remaining*3);normals.extend([0.,0.,1.]*remaining);uvs.extend([(0.,0.)]*remaining)
    indices.extend([0]*(35324*3-len(indices)))
    uv=[x for i in indices for x in uvs[i]]
    triangle_bytes=struct.pack("<"+"H"*len(indices),*indices)
    frame={"vertices":encoded(verts,"f"),"normals":encoded(normals,"f")}
    d["projection_stage"]="native_final";d["projection_fingerprint"]={"geometry_sha256":"a"*64,"projection_npz_sha256":"b"*64,"review_mode":"synthetic"}
    d["mesh_viewer"]={"vertex_count":17821,"triangle_count":35324,"triangles":base64.b64encode(triangle_bytes).decode(),"frames":{k:frame for k in ("neutral","a","b")}}
    d["tiers"]={"compact":list(range(41)),"professional":list(range(351)),"full":list(range(729))}
    png_url="data:image/png;base64,"+base64.b64encode(png()).decode()
    for i in d["images"]:
        i.update(width=92,height=112,crop=[0,0,92,112],display_scale=[1,1],yaw=0,pitch=0,image=png_url)
        for p in i["points"]:
            p["reprojection_display"]=p["display"]
    geo=artifact(root,"geometry.json",d)
    tex=artifact(root,f"texture-{version}.png",png(128,128,1 if version=="v1" else 0))
    uvref=artifact(root,"uv.json",{"schema":"FaceFit-uv-corners-v1","triangles_sha256":hashlib.sha256(triangle_bytes).hexdigest(),"uv_f32le":encoded(uv,"f")})
    mask=artifact(root,"shape-mask.png",png(style=2))
    contour=artifact(root,"shape-contours.json",{"fixture":"synthetic shape-only data"})
    edge=artifact(root,"edge-shapes.json",{"schema":"FaceFit-material-boundaries-v1","mask_layers":[mask],"contour_source":contour})
    video=artifact(root,"synthetic-video.dat",b"not a real video: transport test fixture")
    blend=artifact(root,"synthetic-production-asset.dat",b"not a real blend: transport test fixture")
    light=artifact(root,"light.json",{"schema":"FaceFit-preview-lights-v1","coordinate_space":"native_display","ambient":.24,"lights":[{"type":"directional","vector":[-1,.4,.9],"energy":.8}]})
    image=artifact(root,"source-frame.png",png())
    canny=artifact(root,"edge-overlay.png",png(style=2))
    render=artifact(root,"unlit-preview.png",png(style=1))
    views=[{"id":i,"time_sec":t,"roi":[.2,.25,.6,.6],"original":image,"canny_comparison":canny,"blender_render":render,"candidate_edge_overlay":canny} for i,t in [("a",1.0),("b",2.0)]]
    common={"schema":"FaceFit-stage-candidate-v1","version":version,"geometry_review_sha256":geo["sha256"],"source_video":video,"production_asset":blend,"base_color":tex,"uv":uvref,"edge_shapes":edge,"views":views}
    m={"schema":"FaceFit-production-v1","run_id":"synthetic","version":version,"geometry_review":geo}
    if stage2:m["stage2"]=artifact(root,f"stage2-{version}.json",{**common,"stage":2,"render_mode":"unlit_base_color","canny_mode":"unlit_material_vs_video"})
    if stage3:m["stage3"]=artifact(root,f"stage3-{version}.json",{**common,"stage":3,"lighting":light,"lighting_solution":light})
    return artifact(root,f"manifest-{version}.json",m)["path"]


if __name__=="__main__":
    import argparse
    from facefit_editor.editor_server import Editor
    from facefit_editor.production import ProductionReview
    p=argparse.ArgumentParser();p.add_argument("workspace",type=Path);a=p.parse_args()
    manifest=production_fixture(a.workspace)
    editor=Editor(a.workspace);prod=ProductionReview(editor);prod.open(manifest)
    editor.write_new("synthetic-fourstage.html",prod.html())
    print(a.workspace/"synthetic-fourstage.html")
