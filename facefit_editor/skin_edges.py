"""Stage 2 skin BaseColor evidence, independent of legacy full-render Canny.

Input masks represent independently frozen visibility of the skin material role,
not image color or candidate-dependent segmentation. All evidence is diagnostic;
source shadow/occlusion/eye-rim attribution is not automatically established.
"""
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
from PIL import Image,ImageDraw
from .checkzones import canonical,filehash
from .edge_curve import extract
from .checkzone_projection import source_ref

VERSION="FaceFit-skin-basecolor-v002"
K=np.outer([1,2,1],[1,2,1]).astype(np.float32)
YY,XX=np.mgrid[-1:2,-1:2].astype(np.float32)
def masked_canny(gray,valid):
    """Normalized masked Gaussian and local-plane derivatives near support boundaries."""
    gray=np.asarray(gray);valid=np.asarray(valid,dtype=bool)
    if gray.ndim!=2 or gray.dtype!=np.uint8 or gray.shape!=valid.shape:raise ValueError("gray/support mismatch")
    v=valid.astype(np.float32);p=gray.astype(np.float32)
    def filt(x,k):return cv2.filter2D(x,cv2.CV_32F,k,borderType=cv2.BORDER_CONSTANT)
    ww=filt(v,K);g=np.rint(filt(p*v,K)/np.maximum(ww,1e-8))
    g0=cv2.GaussianBlur(gray,(3,3),0);g[ww==16]=g0[ww==16];g*=v
    mx=filt(v,K*XX);my=filt(v,K*YY);mxx=filt(v,K*XX*XX);mxy=filt(v,K*XX*YY);myy=filt(v,K*YY*YY)
    t=filt(g,K);tx=filt(g,K*XX);ty=filt(g,K*YY);n=np.maximum(ww,1e-8)
    A=mxx-mx*mx/n;B=mxy-mx*my/n;C=myy-my*my/n;U=tx-mx*t/n;V=ty-my*t/n;det=A*C-B*B
    enough=(filt(v,np.ones((3,3),np.float32))>=4)&(det>1e-5)&valid
    gx=np.where(enough,8*(U*C-V*B)/np.maximum(det,1e-12),0);gy=np.where(enough,8*(V*A-U*B)/np.maximum(det,1e-12),0)
    core=cv2.erode(valid.astype('uint8'),np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    gx[core]=cv2.Sobel(g0,cv2.CV_16S,1,0,ksize=3)[core];gy[core]=cv2.Sobel(g0,cv2.CV_16S,0,1,ksize=3)[core]
    gx=np.clip(np.rint(gx),-32767,32767).astype('int16');gy=np.clip(np.rint(gy),-32767,32767).astype('int16')
    return (cv2.Canny(gx,gy,40,100)>0)&enough,enough

def binary(path):
    a=np.array(Image.open(path).convert("L"))
    if not np.all(np.isin(a,[0,255])):raise ValueError("expected binary mask")
    return a>0

def compare_images(source,render,skin_role,coverage,source_visibility=None):
    """Same support and sufficient derivative neighborhood on both sides.
    Geometry-only coverage is an independently frozen binary reference.
    Reject candidate alpha changes rather than allowing candidate to shrink support.
    """
    source=np.asarray(source);render=np.asarray(render);s=np.asarray(skin_role,dtype=bool);c=np.asarray(coverage,dtype=bool)
    if source.shape!=(*s.shape,3) or render.shape!=(*s.shape,4) or c.shape!=s.shape:raise ValueError("viewport shape mismatch")
    if not np.array_equal(render[:,:,3]==255,c):raise ValueError("candidate changed frozen geometry coverage")
    valid=s&c
    if source_visibility is not None:
        vis=np.asarray(source_visibility,dtype=bool)
        if vis.shape!=s.shape:raise ValueError("source visibility size mismatch")
        valid&=vis
    a,g=masked_canny(cv2.cvtColor(source,cv2.COLOR_RGB2GRAY),valid)
    b,gg=masked_canny(cv2.cvtColor(render[:,:,:3],cv2.COLOR_RGB2GRAY),valid)
    if not np.array_equal(g,gg):raise ValueError("gradient support mismatch")
    return a,b,valid,g

def generate(root,manifest,zone_dir,out):
    """Build new, immutable evidence from hash-locked references. No official scoring."""
    root=Path(root).resolve(strict=True);zone_dir=Path(zone_dir).resolve(strict=True);out=Path(out)
    if not zone_dir.is_relative_to(root) or not out.resolve().is_relative_to(root):raise ValueError("outside workspace")
    if out.exists():raise ValueError("immutable output already exists")
    core=json.loads((zone_dir/"projection-evidence.json").read_bytes())
    definition=json.loads((zone_dir/"zone-definition.json").read_bytes())
    zsha=filehash(zone_dir/"zone-definition.json")
    m=json.loads(Path(manifest).read_bytes())
    if m.get("schema")!=VERSION+"-input" or m.get("zone_sha256")!=zsha or core["zone_sha256"]!=zsha or m.get("geometry_sha256")!=definition["geometry_sha256"] or m.get("projection_sha256")!=filehash(zone_dir/"projection-evidence.json"):raise ValueError("skin input/projection identity mismatch")
    rows=[];seen=set()
    for f in m["frames"]:
        fid=f["frame"]
        if fid in seen:raise ValueError("duplicate frame")
        seen.add(fid);old=next((x for x in core["frames"] if x["stage"]==2 and x["frame"]==fid),None)
        if old is None or f["pose_sha256"]!=old["pose"]["pose_sha256"] or f["source"]["sha256"]!=old["source_sha256"]:raise ValueError("different pose or source")
        if f.get("render_mode")!="skin_basecolor_emission_rgba" or f.get("support_origin")!="frozen_material_role_visibility":raise ValueError("skin render and frozen geometric support required")
        source=source_ref(root,f["source"]);render=source_ref(root,f["render"])
        l,t,r,b=map(int,f["input_crop_xyxy"]); x,y,X,Y=map(int,old["source_crop_xyxy"])
        src0=np.array(Image.open(source).convert("RGB"));rgba0=np.array(Image.open(render).convert("RGBA"))
        if src0.shape[:2]!=rgba0.shape[:2] or not (0<=l<=x<X<=r<=src0.shape[1] and 0<=t<=y<Y<=b<=src0.shape[0]):raise ValueError("same unscaled viewport required")
        src=src0[t:b,l:r];rgba=rgba0[t:b,l:r];skin=binary(source_ref(root,f["visible_skin"]));coverage=binary(source_ref(root,f["frozen_coverage"]))
        vis=binary(source_ref(root,f["source_visibility"])) if f.get("source_visibility") else None
        a,bb,support,gradient=compare_images(src,rgba,skin,coverage,vis)
        crop=np.s_[y-t:Y-t,x-l:X-l]
        a,bb,support,gradient,src,rgba=[v[crop] for v in (a,bb,support,gradient,src,rgba)]
        entries=[]
        for rr in old["regions"]:
            mp=(zone_dir/rr["mask_path"]).resolve(strict=True)
            if not mp.is_relative_to(zone_dir):raise ValueError("zone outside root")
            zm=binary(mp)
            if zm.shape!=support.shape:raise ValueError("zone projection shape mismatch")
            entries.append((rr,zm,support&zm))
        rows.append((f,old,src,rgba,a,bb,support,gradient,entries))
    out.mkdir(parents=True)
    def save(path,im):
        Image.fromarray(im).save(path)
        return {"path":path.relative_to(out).as_posix(),"sha256":filehash(path)}
    records=[]
    for f,old,src,rgba,a,b,support,gradient,entries in rows:
        d=out/f"s2-{f['frame']:06}";d.mkdir()
        comp=np.zeros((*a.shape,3),np.uint8);comp[a]=[65,190,255];comp[b]=np.maximum(comp[b],[255,90,80])
        row={"frame":f["frame"],"stage":2,"source_sha256":f["source"]["sha256"],"render_sha256":f["render"]["sha256"],"pose_sha256":f["pose_sha256"],"status":"pending_source_visibility_and_photometric_attribution","approval":False,"official_score":None,"source_visibility_review":f.get("source_visibility_review","pending"),"model":save(d/"skin-basecolor.png",rgba),"source_raw":save(d/"source-raw.png",a.astype('uint8')*255),"model_raw":save(d/"model-raw.png",b.astype('uint8')*255),"support":save(d/"support.png",support.astype('uint8')*255),"comparison":save(d/"comparison.png",comp),"regions":[]}
        for rr,zm,common in entries:
            zone=rr["zone"];key=hashlib.sha256(zone.encode()).hexdigest()[:16];restricted=common&gradient
            aa=extract((a&restricted).astype('uint8'),diagonal_policy='orthogonal_bridge');cc=extract((b&restricted).astype('uint8'),diagonal_policy='orthogonal_bridge')
            cimg=Image.new("RGB",(a.shape[1]*2,a.shape[0]*2));draw=ImageDraw.Draw(cimg)
            for obj,color in ((aa,(65,190,255)),(cc,(255,90,80))):
                for chain in obj["chains"]:
                    pts=[(round(x*2),round(y*2)) for x,y in chain["curve_xy"]]
                    if len(pts)>1:draw.line(pts,fill=color,width=1)
                    elif pts:draw.point(pts[0],fill=color)
            p=d/(key+"-curve.png");cimg.resize((a.shape[1],a.shape[0]),Image.Resampling.LANCZOS).save(p)
            row["regions"].append({"zone":zone,"mask":save(d/(key+"-support.png"),restricted.astype('uint8')*255),"curve":{"path":p.relative_to(out).as_posix(),"sha256":filehash(p)},"status":"pending_source_visibility_and_photometric_attribution","official_score":None,"curve_score":None})
        records.append(row)
    res={"schema":VERSION,"benchmark":VERSION,"zone_sha256":zsha,"projection_sha256":m["projection_sha256"],"geometry_sha256":m["geometry_sha256"],"input_sha256":filehash(manifest),"approval":False,"official_score":None,"frames":records}
    (out/"skin-evidence.json").write_bytes(canonical(res))
    return res
