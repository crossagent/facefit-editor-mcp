import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from facefit_editor.editor_server import Editor
from facefit_editor.production import ProductionReview, URI
from production_fixture import artifact, production_fixture

class TestProduction(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.manifest=production_fixture(self.root)
        self.p=ProductionReview(Editor(self.root))
    def tearDown(self):self.tmp.cleanup()
    def test_four_stages_and_approval_chain(self):
        r=self.p.open(self.manifest)
        self.assertEqual([r["stages"][str(s)]["available"] for s in range(1,5)],[True,True,True,False])
        keys=[r["stages"][str(s)]["fingerprint"] for s in range(1,4)]
        with self.assertRaises(ValueError):self.p.decision(2,keys[1],"human","approve",confirmed=True)
        with self.assertRaises(ValueError):self.p.decision(1,keys[0],"human","approve")
        self.p.decision(1,keys[0],"human","feedback","check")
        self.assertFalse(self.p.status()["stages"]["1"]["approved"])
        self.p.decision(1,keys[0],"human","approve",confirmed=True)
        self.p.decision(2,keys[1],"designated_verifier","approve",confirmed=True)
        self.assertIn("不含颜色"," ".join(self.p.status()["stages"]["2"]["frozen_if_approved"]))
        self.p.decision(3,keys[2],"human","feedback",reference_selections=[{"id":"a","state":"exclude"}])
        self.assertFalse(self.p.status()["stages"]["3"]["approved"])
        with self.assertRaises(ValueError):self.p.decision(3,keys[2],"human","feedback",reference_selections=[{"id":"no","state":"use"}])
        self.p.decision(3,keys[2],"human","approve",confirmed=True)
        self.assertTrue(self.p.status()["stages"]["3"]["approved"])
        d=self.p.payload(False)
        self.assertTrue(d["stage_data"][2]["texture"].startswith("data:image/png"))
        self.assertIn("light",self.p.html())
    def test_invalid_hash_path_and_unlit_contract(self):
        m=json.loads((self.root/self.manifest).read_text("utf8"))
        m["geometry_review"]["path"]="../outside.json"
        bad=artifact(self.root,"bad.json",m)
        with self.assertRaises(ValueError):self.p.open(bad["path"])
        m=json.loads((self.root/self.manifest).read_text("utf8"))
        s=json.loads((self.root/m["stage2"]["path"]).read_text("utf8"));s["render_mode"]="lit"
        m["stage2"]=artifact(self.root,"bad-stage2.json",s)
        bad=artifact(self.root,"bad-unlit.json",m)
        with self.assertRaises(ValueError):self.p.open(bad["path"])
        self.p.open(self.manifest)
        (self.root/"texture-v1.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):self.p.status()
    def test_iteration_preserves_only_exact_approved_geometry(self):
        r=self.p.open(self.manifest)
        k1=r["stages"]["1"]["fingerprint"];k2=r["stages"]["2"]["fingerprint"]
        self.p.decision(1,k1,"human","approve",confirmed=True)
        self.p.decision(2,k2,"human","approve",confirmed=True)
        new=production_fixture(self.root,version="v2")
        r2=self.p.open(new)
        self.assertTrue(r2["stages"]["1"]["approved"])
        self.assertFalse(r2["stages"]["2"]["approved"])
        with self.assertRaises(ValueError):self.p.decision(2,k2,"human","approve",confirmed=True)
    def test_portable_source_video_snapshot_verifies_selected_frames(self):
        m=json.loads((self.root/self.manifest).read_text("utf8"))
        m["version"]="portable"
        st2=json.loads((self.root/m["stage2"]["path"]).read_text("utf8"))
        st3=json.loads((self.root/m["stage3"]["path"]).read_text("utf8"))
        rows=[]
        for i,v in enumerate(st2["views"]):
            v["source_frame"]=i
            v["original_full"]=v["original"]
            rows.append({"source_frame":i,"time_sec":v["time_sec"],"original_full":v["original_full"]})
        st3["views"]=st2["views"]
        video=st2.pop("source_video")
        st3.pop("source_video")
        evidence={"schema":"FaceFit-source-video-reference-v1","availability":"omitted_review_snapshot","original_video_sha256":video["sha256"],"original_video_size_bytes":35,"frames":rows}
        proof=artifact(self.root,"portable-video-reference.json",evidence)
        st2["source_video_reference"]=proof
        st3["source_video_reference"]=proof
        m["stage2"]=artifact(self.root,"portable-stage2.json",st2)
        m["stage3"]=artifact(self.root,"portable-stage3.json",st3)
        manifest=artifact(self.root,"portable-manifest.json",m)["path"]
        (self.root/video["path"]).unlink()
        status=self.p.open(manifest)
        self.assertEqual(status["stages"]["2"]["source_video_availability"],"portable_frames_only")
        self.assertEqual(status["stages"]["3"]["source_video_availability"],"portable_frames_only")
        self.assertIn("完整源视频未随附",self.p.html())
        # A mismatched crop/source time or frame reference is not silently accepted.
        m["version"]="portable-invalid"
        st2["views"][0]["time_sec"]=42.0
        m["stage2"]=artifact(self.root,"bad-portable-stage2.json",st2)
        bad=artifact(self.root,"bad-portable-manifest.json",m)["path"]
        with self.assertRaises(ValueError):self.p.open(bad)
    def test_actual_material_corner_contract(self):
        import hashlib,base64,struct
        m=json.loads((self.root/self.manifest).read_text("utf8"));m["version"]="material-preview"
        st=json.loads((self.root/m["stage2"]["path"]).read_text("utf8"))
        mesh=json.loads((self.root/m["geometry_review"]["path"]).read_text("utf8"))["mesh_viewer"]
        # 1 triangle each solid, discarded, then remaining textured, no private data.
        raw=struct.pack("<4f",.2,.3,.4,1.)*3+struct.pack("<4f",0,0,0,2.)*3+struct.pack("<4f",1,1,1,0.)*(mesh["triangle_count"]*3-6)
        material={"schema":"FaceFit-preview-materials-v1","triangles_sha256":hashlib.sha256(base64.b64decode(mesh["triangles"])).hexdigest(),"base_color_sha256":st["base_color"]["sha256"],"corners_f32le":base64.b64encode(raw).decode()}
        st["material_preview"]=artifact(self.root,"material-preview.json",material)
        m["stage2"]=artifact(self.root,"stage2-material.json",st)
        manifest=artifact(self.root,"manifest-material.json",m)["path"]
        self.p.open(manifest)
        self.assertEqual(self.p.payload(False)["stage_data"][2]["material_preview"],material["corners_f32le"])
        m["version"]="bad-material-preview"
        material["base_color_sha256"]="a"*64
        st["material_preview"]=artifact(self.root,"bad-material-preview.json",material)
        m["stage2"]=artifact(self.root,"bad-stage2-material.json",st)
        bad=artifact(self.root,"bad-manifest-material.json",m)["path"]
        with self.assertRaises(ValueError):self.p.open(bad)
    def test_exact_region_reference_pose_and_nested_artifact_hash(self):
        import hashlib,base64
        m=json.loads((self.root/self.manifest).read_text("utf8"))
        m["version"]="regions-and-pose"
        stage2=json.loads((self.root/m["stage2"]["path"]).read_text("utf8"))
        stage3=json.loads((self.root/m["stage3"]["path"]).read_text("utf8"))
        pose_data=json.loads((self.root/m["geometry_review"]["path"]).read_text("utf8"))["mesh_viewer"]
        pose={"schema":"FaceFit-reference-pose-preview-v1","geometry_review_sha256":m["geometry_review"]["sha256"],"triangles_sha256":hashlib.sha256(base64.b64decode(pose_data["triangles"])).hexdigest(),"time_sec":1.0,**pose_data["frames"]["neutral"]}
        stage3["preview_pose"]=artifact(self.root,"preview-pose.json",pose)
        lights=json.loads((self.root/stage3["lighting"]["path"]).read_text("utf8"))
        lights["coordinate_space"]="reference_pose_display"
        stage3["lighting"]=artifact(self.root,"pose-lights.json",lights)
        stage2["views"][0]["roi_polygons"]=[[[.17,.23],[.5,.2],[.6,.6],[.2,.7]]]
        stage2["views"][0]["roi_mask"]={"path":"shape-mask.png","sha256":hashlib.sha256((self.root/"shape-mask.png").read_bytes()).hexdigest()}
        m["stage2"]=artifact(self.root,"stage2-regions.json",stage2)
        m["stage3"]=artifact(self.root,"stage3-pose.json",stage3)
        manifest=artifact(self.root,"manifest-regions-pose.json",m)["path"]
        self.p.open(manifest)
        payload=self.p.payload(False)
        self.assertEqual(payload["stage_data"][2]["views"][0]["roi_polygons"],stage2["views"][0]["roi_polygons"])
        self.assertEqual(payload["stage_data"][3]["preview_pose"]["time_sec"],1.0)
        (self.root/"shape-mask.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):self.p.status()
    def test_version_is_immutable_even_across_instances(self):
        self.p.open(self.manifest)
        m=json.loads((self.root/self.manifest).read_text("utf8"))
        m["stage3"]=None
        artifact(self.root,"manifest-conflict.json",m)
        new=ProductionReview(Editor(self.root))
        with self.assertRaises(ValueError):new.open("manifest-conflict.json")
    def test_awaiting_stage2_no_fabrication(self):
        m=production_fixture(self.root,version="geometry-only",stage2=False,stage3=False)
        r=self.p.open(m)
        self.assertTrue(r["stages"]["1"]["available"])
        self.assertFalse(r["stages"]["2"]["available"])
        self.assertEqual(set(self.p.payload(False)["stage_data"].keys()),{1})
        self.assertEqual(len(self.p.payload(False)["stage_data"][1]["views"]),2)
        html=self.p.html()
        self.assertIn("clayOpacitySlider",html)
        self.assertIn("cannyToggle",html)
        self.assertNotIn("729",html)
        self.assertNotIn("iframe",html)
    def test_mcp_stdio_app_resource(self):
        async def run():
            params=StdioServerParameters(command=sys.executable,args=["-m","facefit_editor.editor_server","--workspace",str(self.root)])
            async with stdio_client(params) as (read,write):
                async with ClientSession(read,write) as session:
                    await session.initialize()
                    tools=await session.list_tools()
                    self.assertTrue({"production_open","production_current","production_record_review","production_export_html"}<=set(t.name for t in tools.tools))
                    r=await session.call_tool("production_open",{"manifest":self.manifest})
                    self.assertFalse(r.isError)
                    self.assertEqual((r.structuredContent or json.loads(r.content[0].text))["version"],"v1")
                    resources=await session.list_resources()
                    self.assertIn(URI,[str(r.uri) for r in resources.resources])
                    html=await session.read_resource(URI)
                    self.assertIn("production-data",html.contents[0].text)
                    r=await session.call_tool("production_export_html",{"file":"mcp-export.html"})
                    self.assertFalse(r.isError);self.assertTrue((self.root/"mcp-export.html").exists())
                    first=await session.call_tool("production_current",{})
                    self.assertFalse(first.isError)
                    first_data=first.structuredContent or json.loads(first.content[0].text)
                    second_manifest=production_fixture(self.root,"v2")
                    r=await session.call_tool("production_open",{"manifest":second_manifest})
                    self.assertFalse(r.isError)
                    second=await session.call_tool("production_current",{})
                    self.assertFalse(second.isError)
                    second_data=second.structuredContent or json.loads(second.content[0].text)
                    self.assertNotEqual(first_data["stage_data"]["2"]["texture"],second_data["stage_data"]["2"]["texture"])
                    self.assertEqual(second_data["status"]["version"],"v2")
                    review=await session.call_tool("production_record_review",{"stage":2,"fingerprint":second_data["status"]["stages"]["2"]["fingerprint"],"reviewer":"human","decision":"feedback","feedback":"synthetic feedback"})
                    self.assertFalse(review.isError)
                    result=review.structuredContent or json.loads(review.content[0].text)
                    self.assertTrue((self.root/result["file"]).exists())
        asyncio.run(run())

if __name__=="__main__":unittest.main()
