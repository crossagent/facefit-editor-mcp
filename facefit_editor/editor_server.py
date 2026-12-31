"""Independent FaceFit Editor MCP, scoped to one task workspace."""
from __future__ import annotations
import argparse
import json
import math
import base64
import hashlib
import struct
from pathlib import Path
from typing import Literal
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

HERE=Path(__file__).resolve().parent
URI="ui://gnm-landmark-editor/review.html"
class Editor:
    def __init__(self,workspace:Path):
        self.workspace=workspace.resolve(strict=True)
        if not self.workspace.is_dir():raise ValueError("workspace must be a directory")
        self.data=None;self.document=None;self.changes={};self.tier="compact";self.targets={}
    def path(self,value:str):
        p=Path(value)
        if p.is_absolute():raise ValueError("use workspace-relative paths")
        t=(self.workspace/p).resolve()
        if not t.is_relative_to(self.workspace):raise ValueError("path outside task workspace")
        return t
    def need(self):
        if self.data is None:raise ValueError("open a review document first")
        return self.data
    def open(self,file:str):
        if self.document==file and self.data is not None:return self.summary()
        if self.changes:raise ValueError("current review has changes; save it and start a fresh editor session for a different document")
        p=self.path(file); d=json.loads(p.read_text("utf-8-sig"))
        if d["schema"]!="GNM-GLR-click-review-v1" or d["point_count"]!=729:raise ValueError("invalid review data")
        imgs=d["images"]
        if not imgs or len({i["id"] for i in imgs})!=len(imgs):raise ValueError("invalid source list")
        ids=[p["vertex"] for p in imgs[0]["points"]]
        if len(ids)!=729 or len(set(ids))!=729:raise ValueError("invalid correspondence")
        for i in imgs:
            if [p["id"] for p in i["points"]]!=list(range(729)) or [p["vertex"] for p in i["points"]]!=ids:raise ValueError("inconsistent point index")
        tiers=d["tiers"]
        if set(tiers)!={"compact","professional","full"} or not set(tiers["compact"])<=set(tiers["professional"])<=set(tiers["full"]) or set(tiers["full"])!=set(range(729)):raise ValueError("invalid review tiers")
        if set(d["model_fingerprint"])!={"glr_metadata_sha256","gnm_head_sha256"}:raise ValueError("missing model fingerprint")
        mv=d.get("mesh_viewer")
        if mv is not None:
            if d.get("projection_stage")!="native_final" or not isinstance(d.get("projection_fingerprint"),dict):
                raise ValueError("3D review requires final native projection provenance")
            required={"geometry_sha256","projection_npz_sha256","review_mode"}
            fp=d["projection_fingerprint"]
            if not required <= set(fp) or any(len(fp[k])!=64 or any(c not in "0123456789abcdef" for c in fp[k]) for k in ("geometry_sha256","projection_npz_sha256")):
                raise ValueError("invalid model projection fingerprint")
            if mv["vertex_count"]!=17821 or mv["triangle_count"]!=35324 or set(mv["frames"])!={"neutral",*(i["id"] for i in imgs)}:
                raise ValueError("unexpected GNM mesh topology/frames")
            tri=base64.b64decode(mv["triangles"],validate=True)
            if len(tri)!=35324*6 or max(v[0] for v in struct.iter_unpack("<H",tri))>=17821 or max(ids)>=17821 or min(ids)<0:
                raise ValueError("mesh triangle or landmark indices invalid")
            for frame in mv["frames"].values():
                for field in ("vertices","normals"):
                    raw=base64.b64decode(frame[field],validate=True)
                    if len(raw)!=17821*12 or not all(math.isfinite(v[0]) for v in struct.iter_unpack("<f",raw)):
                        raise ValueError("invalid 3D frame data")
            for i in imgs:
                for q in i["points"]:
                    for field in ("xy","display","reprojected","reprojection_display"):
                        if len(q[field])!=2 or not all(math.isfinite(v) for v in q[field]):
                            raise ValueError("invalid photo coordinate")
        self.data=d;self.document=file;self.changes={};self.tier="compact";self.targets={}
        return self.summary()
    def summary(self):
        d=self.need();return {"document":self.document,"tier":self.tier,"tiers":{k:len(v) for k,v in d["tiers"].items()},"images":[{"id":i["id"],"kind":i["kind"],"sha256":i["sha256"],"original_wh":i["original_wh"],"candidate_visible":sum(self.status(i,p) in ("candidate","approved","corrected") and p["id"] in d["tiers"][self.tier] for p in i["points"])} for i in d["images"]],"decisions":len(self.changes),"human_gate":"Human geometry approval remains separate"}
    def status(self,i,p): return self.changes.get((i["id"],p["id"]),{}).get("status",p["state"])
    def source(self,image_id:str,point_id:int):
        if isinstance(point_id,bool) or not isinstance(point_id,int) or not 0<=point_id<729:raise ValueError("point ID must be 0..728")
        i=next((i for i in self.need()["images"] if i["id"]==image_id),None)
        if i is None:raise ValueError("unknown source image")
        return i,i["points"][point_id]
    def point(self,point_id:int):
        rows=[]
        for i in self.need()["images"]:
            _,p=self.source(i["id"],point_id)
            c=self.changes.get((i["id"],point_id),{})
            rows.append({"image_id":i["id"],"point_id":point_id,"vertex":p["vertex"],"region":p["region"],"original_xy":c.get("original_xy",p["xy"]),"initial_xy":p["xy"],"reprojected":p["reprojected"],"weight":p["weight"],"auto_state":p["state"],"state":self.status(i,p),"provenance":c.get("provenance","model")})
        return rows
    def decision(self,image_id,point_id,status,original_xy=None,provenance="agent_proposal"):
        i,p=self.source(image_id,point_id)
        if status not in ("approved","corrected","uncertain","hidden"):raise ValueError("unknown review status")
        if status=="corrected":
            if original_xy is None or len(original_xy)!=2 or any(not math.isfinite(x) or x<0 or x>=m for x,m in zip(original_xy,i["original_wh"])):raise ValueError("corrected original-image coordinate out of bounds")
        else:original_xy=p["xy"]
        r={"image_id":i["id"],"image_sha256":i["sha256"],"point_id":p["id"],"vertex":p["vertex"],"region":p["region"],"status":status,"original_xy":original_xy,"initial_xy":p["xy"],"provenance":provenance}
        if self.need().get("mesh_viewer") is not None:r["model_projection_xy"]=p["reprojected"]
        self.changes[(image_id,point_id)]=r;return r
    def import_review(self,file):
        d=self.need();j=json.loads(self.path(file).read_text("utf-8-sig"))
        return self.import_payload(j)
    def import_payload(self,j):
        d=self.need()
        if j.get("schema")!=d["schema"] or j.get("point_count")!=729 or j.get("model_fingerprint")!=d["model_fingerprint"]:raise ValueError("model or review version mismatch")
        if d.get("projection_fingerprint") is not None and j.get("projection_fingerprint")!=d["projection_fingerprint"]:
            raise ValueError("model projection version mismatch")
        previous=self.changes;self.changes={}
        try:
            for r in j["changes"]:
                i,p=self.source(r["image_id"],r["point_id"])
                if (i["id"],p["id"]) in self.changes or i["sha256"]!=r["image_sha256"] or p["vertex"]!=r["vertex"] or p["xy"]!=r["initial_xy"]:raise ValueError("duplicate or mismatched source/index/initial coordinate")
                if d.get("mesh_viewer") is not None and r.get("model_projection_xy")!=p["reprojected"]:
                    raise ValueError("reviewed projection coordinate mismatch")
                self.decision(i["id"],p["id"],r["status"],r["original_xy"],provenance=("agent_proposal" if r.get("provenance")=="agent_proposal" else "imported_reviewer_record"))
        except Exception:self.changes=previous;raise
        return self.summary()
    def payload(self):
        d=self.need()
        return {**({"projection_stage":d["projection_stage"],"projection_fingerprint":d["projection_fingerprint"]} if d.get("mesh_viewer") is not None else {}),"schema":d["schema"],"model":d["model"],"source":d["source"],"point_count":729,"tier":self.tier,"model_fingerprint":d["model_fingerprint"],"anchor_definition":d.get("anchor_basis",{}),
         "changes":list(self.changes.values()),"observations":[{"image_id":i["id"],"image_sha256":i["sha256"],"image_wh":i["original_wh"],"points":[{"point_id":p["id"],"vertex":p["vertex"],"region":p["region"],"initial_xy":p["xy"],"original_xy":self.changes.get((i["id"],p["id"]),{}).get("original_xy",p["xy"]),"status":self.status(i,p),"weight":p["weight"],"reviewed":(i["id"],p["id"]) in self.changes and self.changes[(i["id"],p["id"])]["provenance"]=="imported_reviewer_record","provenance":self.changes.get((i["id"],p["id"]),{}).get("provenance","model")} for p in i["points"]]} for i in d["images"]]}
    def write_new(self,file,content):
        p=self.path(file)
        if p.exists():raise ValueError("use a fresh output file; never overwrite a review")
        if not p.parent.is_dir():raise ValueError("create output directory in assigned workspace first")
        with p.open("x",encoding="utf-8") as f:f.write(content)
        return {"file":file,"bytes":p.stat().st_size}
    def html(self,embedded=False):
        d=dict(self.need());d["initialChanges"]=list(self.changes.values());d["mcp_embedded"]=embedded;d["preview_targets"]=list(self.targets.values())
        if not d.get("mesh_viewer"):raise ValueError("a completed native 3D result is required for the Editor UI")
        t=(HERE/"template_3d.html").read_text("utf8")
        return t.replace("__DATA__",json.dumps(d,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c"))
def make_server(workspace:Path,models=None,engine_python=None,gnm_source=None):
    e=Editor(workspace);m=FastMCP("FaceFit Editor")
    read=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False)
    edit=ToolAnnotations(readOnlyHint=False,destructiveHint=False,idempotentHint=True,openWorldHint=False)
    @m.resource(URI,name="FaceFit Editor",mime_type="text/html;profile=mcp-app",meta={"ui":{"prefersBorder":False}})
    def app()->str:
        return e.html(embedded=True)
    @m.tool(meta={"ui":{"resourceUri":URI,"visibility":["model","app"]},"ui/resourceUri":URI},annotations=edit)
    def review_open(document:str)->dict:
        """Open workspace-relative review-data.json, one editor document per session. Display a new selection without modifying source."""
        return e.open(document)
    @m.tool(annotations=read)
    def review_status()->dict:
        """Read document, three review tiers, per-photo visible candidate counts and edits."""
        return e.summary()
    @m.tool(annotations=edit)
    def review_set_tier(tier:Literal["compact","professional","full"])->dict:
        """Choose human-auditable point density; no changes to observations."""
        e.need();e.tier=tier;return e.summary()
    @m.tool(annotations=read)
    def review_get_point(point_id:int)->list[dict]:
        """Inspect the matching point over every image, including original coordinates, state, and provenance."""
        return e.point(point_id)
    @m.tool(annotations=read)
    def review_get_batch(point_ids:list[int])->dict:
        """Inspect corresponding point IDs across photos without running the model."""
        if not 1<=len(point_ids)<=729 or len(set(point_ids))!=len(point_ids):raise ValueError("unique point IDs required")
        return {"points":{str(k):e.point(k) for k in point_ids}}
    @m.tool(annotations=edit)
    def review_set_3d_targets(targets:list[dict],replace:bool=True)->dict:
        """Stage immutable 3D vertex displacement intents (mm), preview in all photos. No original image or GNM parameter is changed."""
        d=e.need();v=d.get("preview3d")
        if not v:raise ValueError("open a native 3D candidate first")
        staged={} if replace else dict(e.targets);seen=set()
        for row in targets:
            i=row["point_id"];delta=row["delta_mm"]
            if isinstance(i,bool) or not isinstance(i,int) or not 0<=i<729 or i in seen or row.get("vertex")!=v["vertex_indices"][i] or len(delta)!=3 or not all(math.isfinite(x) for x in delta) or math.hypot(*delta)>v["max_delta_mm"]+.001:raise ValueError("invalid 3D target")
            seen.add(i);staged[i]={"point_id":i,"vertex":row["vertex"],"delta_mm":delta}
        e.targets=staged;return {"targets":len(staged),"note":"preview only"}
    @m.tool(annotations=edit)
    def review_import_3d_targets(record:dict)->dict:
        """Accept an explicit 3D target record from UI, bound to exact previous native projection version."""
        d=e.need()
        if record.get("schema")!="FaceFit-3d-targets-v1" or record.get("candidate_fingerprint")!=d.get("projection_fingerprint"):raise ValueError("stale candidate")
        return review_set_3d_targets(record["targets"],True)
    @m.tool(annotations=edit)
    def review_export_targets(file:str)->dict:
        """Write a new task-local 3D target record for the next official Fitter solve."""
        d=e.need();record={"schema":"FaceFit-3d-targets-v1","candidate_fingerprint":d["projection_fingerprint"],"targets":list(e.targets.values()),"approved":False}
        return e.write_new(file,json.dumps(record,ensure_ascii=False,indent=2))
    @m.tool(annotations=edit)
    def review_export_html(file:str)->dict:
        """Export current offline interactive HTML as a new workspace-relative file for human review."""
        return e.write_new(file,e.html())
    from .workflow import register
    import sys
    register(m,e,models,engine_python or sys.executable,gnm_source)
    from .production import register_production
    register_production(m,e)
    return m
def main():
    import sys
    p=argparse.ArgumentParser(description="FaceFit Editor MCP — native GNM dependency")
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--models",type=Path)
    p.add_argument("--engine-python",type=Path)
    p.add_argument("--gnm-source",type=Path)
    args=p.parse_args();make_server(args.workspace,args.models,args.engine_python,args.gnm_source).run()
if __name__=="__main__":main()
