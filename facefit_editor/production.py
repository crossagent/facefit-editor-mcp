"""Versioned, local four-stage review. Rendering/selection stays with production Agents."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from mcp.types import ToolAnnotations

URI = "ui://facefit-production/review.html"
SCHEMA = "FaceFit-production-v1"
GEOMETRY_SCHEMA = "FaceFit-geometry-review-v1"
MAX_IMAGE = 12 * 1024 * 1024
MAX_UI = 90 * 1024 * 1024
IDENT = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
HEX = re.compile(r"^[0-9a-f]{64}$")
LOCKS = {
    1: ["身份参数与头模几何", "每帧相机、姿态与表情"],
    2: ["UV 布局", "妆容边缘形状与位置（不含颜色）"],
    3: ["经验证的光源布局", "明暗关系"],
}


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def _id(v):
    if not isinstance(v, str) or not IDENT.fullmatch(v):
        raise ValueError("invalid ID")
    return v


def _n(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError("finite number required")
    return v


class ProductionReview:
    def __init__(self, editor):
        self.editor = editor
        self.manifest = None
        self.active = None
        self.manifest_sha = None

    def _file(self, ref):
        if not isinstance(ref, dict) or set(ref) != {"path", "sha256"} or not isinstance(ref["sha256"], str) or not HEX.fullmatch(ref["sha256"]):
            raise ValueError("artifact requires a workspace-relative path and SHA-256")
        p = self.editor.path(ref["path"])
        if not p.is_file():
            raise ValueError("artifact not found")
        with p.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != ref["sha256"]:
            raise ValueError("artifact hash mismatch: " + ref["path"])
        return p

    def _json(self, ref):
        p = self._file(ref)
        if p.stat().st_size > MAX_UI:
            raise ValueError("JSON artifact too large")
        return json.loads(p.read_text("utf-8-sig"))

    def _image(self, ref):
        p = self._file(ref)
        if p.stat().st_size > MAX_IMAGE:
            raise ValueError("image artifact too large")
        b = p.read_bytes()
        if b.startswith(b"\x89PNG\r\n\x1a\n"):
            kind = "png"
        elif b.startswith(b"\xff\xd8\xff"):
            kind = "jpeg"
        else:
            raise ValueError("only local PNG/JPEG artifacts are accepted")
        return "data:image/" + kind + ";base64," + base64.b64encode(b).decode("ascii")

    def _geometry(self, ref):
        j = self._json(ref)
        if not isinstance(j, dict) or j.get("schema") != GEOMETRY_SCHEMA:
            raise ValueError("geometry_review must use schema FaceFit-geometry-review-v1")
        version = _id(j["version"])
        backend = str(j.get("backend") or "unknown")
        if not 1 <= len(backend) <= 64:
            raise ValueError("invalid geometry backend")
        mv = j.get("mesh_viewer")
        if not isinstance(mv, dict):
            raise ValueError("stage 1 geometry_review requires mesh_viewer")
        vc = mv.get("vertex_count")
        tc = mv.get("triangle_count")
        if isinstance(vc, bool) or not isinstance(vc, int) or not 3 <= vc <= 65535:
            raise ValueError("invalid mesh vertex_count (WebGL u16 supports 3..65535)")
        if isinstance(tc, bool) or not isinstance(tc, int) or not 1 <= tc <= 200000:
            raise ValueError("invalid mesh triangle_count")
        tri = base64.b64decode(mv["triangles"], validate=True)
        if len(tri) != tc * 6 or max(v[0] for v in struct.iter_unpack("<H", tri)) >= vc:
            raise ValueError("invalid mesh triangle indices")
        frames = mv.get("frames")
        if not isinstance(frames, dict) or "neutral" not in frames:
            raise ValueError("mesh_viewer requires at least a 'neutral' frame")
        checked_frames = {}
        for fname, frame in frames.items():
            if not isinstance(fname, str) or not 1 <= len(fname) <= 80 or not isinstance(frame, dict):
                raise ValueError("invalid mesh frame name")
            for field in ("vertices", "normals"):
                raw = base64.b64decode(frame[field], validate=True)
                if len(raw) != vc * 12 or any(not math.isfinite(v[0]) for v in struct.iter_unpack("<f", raw)):
                    raise ValueError(f"invalid 3D {field} data in frame {fname}")
            checked_frames[fname] = {"vertices": frame["vertices"], "normals": frame["normals"]}

        views = j.get("views")
        if not isinstance(views, list) or not 1 <= len(views) <= 20:
            raise ValueError("stage 1 geometry_review requires 1 to 20 multi-angle views")
        seen = set()
        out_views = []
        for view in views:
            vid = _id(view["id"])
            if vid in seen:
                raise ValueError("duplicate stage 1 view ID")
            seen.add(vid)
            kind = view.get("kind", "photo")
            if kind not in ("photo", "video"):
                raise ValueError("stage 1 view kind must be 'photo' or 'video'")
            yaw = _n(view.get("yaw", 0.0))
            pitch = _n(view.get("pitch", 0.0))
            out_views.append({
                "id": vid,
                "kind": kind,
                "yaw": round(float(yaw), 2),
                "pitch": round(float(pitch), 2),
                "original": self._image(view["original"]),
                "clay_render": self._image(view["clay_render"]),
                "clay_canny": self._image(view["clay_canny"]),
            })
        mesh_data = {
            "vertex_count": vc,
            "triangle_count": tc,
            "triangles": mv["triangles"],
            "frames": checked_frames,
        }
        stage1_data = {
            "version": version,
            "backend": backend,
            "views": out_views,
            "frames": list(checked_frames.keys()),
        }
        return mesh_data, stage1_data

    def _uv(self, ref, mesh):
        j = self._json(ref)
        tri = base64.b64decode(mesh["triangles"], validate=True)
        if j.get("schema") != "FaceFit-uv-corners-v1" or j.get("triangles_sha256") != hashlib.sha256(tri).hexdigest():
            raise ValueError("UV artifact is not bound to the frozen native triangle order")
        raw = base64.b64decode(j["uv_f32le"], validate=True)
        if len(raw) != mesh["triangle_count"] * 3 * 8 or any(not math.isfinite(v[0]) for v in struct.iter_unpack("<f", raw)):
            raise ValueError("invalid per-corner UV array")
        return j["uv_f32le"]

    def _preview_materials(self, ref, mesh, base_color_sha):
        j = self._json(ref)
        tri = base64.b64decode(mesh["triangles"], validate=True)
        if (
            j.get("schema") != "FaceFit-preview-materials-v1"
            or j.get("triangles_sha256") != hashlib.sha256(tri).hexdigest()
            or j.get("base_color_sha256") != base_color_sha
        ):
            raise ValueError("browser material groups must bind exact native topology and Base Color")
        raw = base64.b64decode(j["corners_f32le"], validate=True)
        if len(raw) != mesh["triangle_count"] * 3 * 16:
            raise ValueError("invalid material corner array")
        modes = []
        for rgb_mode in struct.iter_unpack("<4f", raw):
            if any(not math.isfinite(x) or not 0 <= x <= 1 for x in rgb_mode[:3]) or rgb_mode[3] not in (0.0, 1.0, 2.0):
                raise ValueError("invalid actual material color or mode")
            modes.append(rgb_mode[3])
        if any(not modes[i] == modes[i + 1] == modes[i + 2] for i in range(0, len(modes), 3)):
            raise ValueError("material mode must be uniform within each triangle")
        return j["corners_f32le"]

    def _boundary_shapes(self, ref):
        j = self._json(ref)
        if j.get("schema") != "FaceFit-material-boundaries-v1" or not isinstance(j.get("mask_layers"), list) or not 1 <= len(j["mask_layers"]) <= 100:
            raise ValueError("edge shapes require a versioned material-boundary manifest")
        for mask in j["mask_layers"]:
            self._file(mask)
        self._file(j["contour_source"])
        return j

    def _check_zones(self, ref, mesh, valid_view_ids):
        j = self._json(ref)
        tri = base64.b64decode(mesh["triangles"], validate=True)
        if j.get("schema") != "FaceFit-stage-checkzones-v1" or j.get("triangles_sha256") != hashlib.sha256(tri).hexdigest():
            raise ValueError("check_zones artifact must use FaceFit-stage-checkzones-v1 bound to frozen native triangles")
        if j.get("official_score") is not None or j.get("approval") is not False:
            raise ValueError("check_zones evidence is diagnostic only; official_score must be null and approval false")
        zones_in = j.get("zones")
        if not isinstance(zones_in, list) or not 1 <= len(zones_in) <= 32:
            raise ValueError("check_zones requires 1 to 32 zones")
        zone_ids = set()
        zones_out = []
        tc = mesh["triangle_count"]
        for z in zones_in:
            zid = _id(z["id"])
            if zid in zone_ids:
                raise ValueError("duplicate check_zone id")
            zone_ids.add(zid)
            tids = z.get("triangle_ids")
            if not isinstance(tids, list) or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < tc for i in tids):
                raise ValueError(f"invalid triangle_ids in check_zone {zid}")
            zones_out.append({
                "id": zid,
                "label": str(z.get("label") or zid)[:40],
                "triangle_ids": tids,
                "abstain": bool(z.get("abstain", zid.startswith("ear"))),
            })
        views_in = j.get("views")
        if not isinstance(views_in, list) or not views_in:
            raise ValueError("check_zones requires per-view aligned skin evidence")
        seen_v = set()
        views_out = {}
        for v in views_in:
            vid = _id(v["id"])
            if vid not in valid_view_ids or vid in seen_v:
                raise ValueError(f"unknown or duplicate check_zones view: {vid}")
            seen_v.add(vid)
            regs_out = {}
            for r in v.get("regions", []):
                rz = _id(r["zone"])
                if rz not in zone_ids:
                    raise ValueError(f"unknown zone in check_zones view {vid}: {rz}")
                m = r.get("metrics") or {}
                regs_out[rz] = {
                    "zone": rz,
                    "mask": self._image(r["mask"]),
                    "status": str(r.get("status") or "pending_human"),
                    "metrics": {
                        "support_pixels": int(m["support_pixels"]) if m.get("support_pixels") is not None else None,
                        "target_edges": int(m["target_edges"]) if m.get("target_edges") is not None else None,
                        "model_edges": int(m["model_edges"]) if m.get("model_edges") is not None else None,
                        "target_recall": _n(m["target_recall"]) if m.get("target_recall") is not None else None,
                        "reverse_precision": _n(m["reverse_precision"]) if m.get("reverse_precision") is not None else None,
                        "f1": _n(m["f1"]) if m.get("f1") is not None else None,
                    },
                }
            views_out[vid] = {
                "support_mask": self._image(v["support_mask"]),
                "skin_render": self._image(v["skin_render"]),
                "aligned_canny": self._image(v["aligned_canny"]),
                "macro_active_zones": v.get("macro_active_zones"),
                "regions": regs_out,
            }
        return {
            "benchmark": str(j.get("benchmark") or "FaceFit-skin-basecolor-v002-aligned"),
            "skin_only": bool(j.get("skin_only", True)),
            "edge_mode": str(j.get("edge_mode") or "masked_lab_dizenzo"),
            "official_score": None,
            "approval": False,
            "zones": zones_out,
            "views": views_out,
        }

    def _lighting(self, ref, coordinate_space="native_display"):
        j = self._json(ref)
        if j.get("schema") != "FaceFit-preview-lights-v1" or j.get("coordinate_space") != coordinate_space:
            raise ValueError("lighting preview coordinates do not match the model preview")
        ambient = _n(j["ambient"])
        if not 0 <= ambient <= 4:
            raise ValueError("invalid ambient strength")
        lights = j["lights"]
        if not isinstance(lights, list) or not 1 <= len(lights) <= 8:
            raise ValueError("one to eight preview lights required")
        result = []
        for lamp in lights:
            if lamp.get("type") not in ("directional", "point"):
                raise ValueError("preview supports directional/point lights only")
            vec = lamp["vector"]
            if not isinstance(vec, list) or len(vec) != 3 or not all(abs(_n(v)) <= 100 for v in vec) or (lamp["type"] == "directional" and math.hypot(*vec) < 1e-9):
                raise ValueError("invalid lamp vector")
            energy = _n(lamp["energy"])
            if not 0 <= energy <= 20:
                raise ValueError("invalid relative lamp energy")
            result.append({"type": lamp["type"], "vector": vec, "energy": energy})
        return {"ambient": ambient, "lights": result}

    @staticmethod
    def _roi(box):
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("ROI must be normalized [left, top, width, height]")
        x, y, w, h = map(_n, box)
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 1.000001 or y + h > 1.000001:
            raise ValueError("ROI outside image")
        return box

    def _preview_pose(self, ref, mesh, geometry_hash):
        j = self._json(ref)
        if j.get("schema") != "FaceFit-reference-pose-preview-v1" or j.get("geometry_review_sha256") != geometry_hash:
            raise ValueError("reference pose must bind the selected native geometry")
        tri = base64.b64decode(mesh["triangles"], validate=True)
        if j.get("triangles_sha256") != hashlib.sha256(tri).hexdigest():
            raise ValueError("reference pose triangle order mismatch")
        if _n(j["time_sec"]) < 0:
            raise ValueError("reference pose time must be nonnegative")
        for field in ("vertices", "normals"):
            raw = base64.b64decode(j[field], validate=True)
            if len(raw) != mesh["vertex_count"] * 12 or any(not math.isfinite(v[0]) for v in struct.iter_unpack("<f", raw)):
                raise ValueError("invalid reference pose geometry")
        return {"vertices": j["vertices"], "normals": j["normals"], "time_sec": j["time_sec"]}

    @staticmethod
    def _polygons(polygons):
        if not isinstance(polygons, list) or not 1 <= len(polygons) <= 100:
            raise ValueError("invalid detection region contours")
        for ring in polygons:
            if not isinstance(ring, list) or not 3 <= len(ring) <= 3000:
                raise ValueError("invalid region contour")
            for point in ring:
                if not isinstance(point, list) or len(point) != 2 or any(not 0 <= _n(v) <= 1 for v in point):
                    raise ValueError("region contour outside image")
        return polygons

    def _video_evidence(self, doc):
        local = doc.get("source_video")
        portable = doc.get("source_video_reference")
        if (local is None) == (portable is None):
            raise ValueError("provide exactly one full source video or portable source-video reference")
        if local is not None:
            self._file(local)
            return "verified_local_video", None
        j = self._json(portable)
        original_sha = j.get("original_video_sha256")
        original_size = j.get("original_video_size_bytes")
        if (
            j.get("schema") != "FaceFit-source-video-reference-v1"
            or j.get("availability") != "omitted_review_snapshot"
            or not isinstance(original_sha, str)
            or not HEX.fullmatch(original_sha)
            or isinstance(original_size, bool)
            or not isinstance(original_size, int)
            or original_size <= 0
        ):
            raise ValueError("invalid portable source-video evidence")
        rows = j.get("frames")
        if not isinstance(rows, list) or not 2 <= len(rows) <= 40:
            raise ValueError("portable snapshot requires selected original frame evidence")
        frames = {}
        for row in rows:
            f = row.get("source_frame")
            t = _n(row["time_sec"])
            if isinstance(f, bool) or not isinstance(f, int) or f < 0 or t < 0 or f in frames:
                raise ValueError("invalid or duplicate portable source frame")
            self._file(row["original_full"])
            frames[f] = row
        return "portable_frames_only", frames

    def _stage(self, stage, doc, mesh, geometry_hash, uv_hash=None, edge_hash=None):
        if not isinstance(doc, dict) or doc.get("schema") != "FaceFit-stage-candidate-v1" or doc.get("stage") != stage:
            raise ValueError("invalid stage candidate")
        if stage == 2 and (doc.get("render_mode") != "unlit_base_color" or doc.get("canny_mode") != "unlit_material_vs_video"):
            raise ValueError("stage 2 must use unlit Base Color renders and material-vs-video Canny")
        version = _id(doc["version"])
        if doc["geometry_review_sha256"] != geometry_hash:
            raise ValueError("stage candidate does not use selected geometry")
        video_availability, portable_frames = self._video_evidence(doc)
        for key in ("pose_parameters", "verification_record"):
            if key in doc:
                self._file(doc[key])
        views = doc["views"]
        if not isinstance(views, list) or not 2 <= len(views) <= 20:
            raise ValueError("two to twenty selected frames required")
        seen = set()
        rows = []
        for view in views:
            vid = _id(view["id"])
            if vid in seen:
                raise ValueError("duplicate view")
            seen.add(vid)
            t = _n(view["time_sec"])
            if t < 0:
                raise ValueError("invalid frame time")
            if portable_frames is not None:
                source_frame = view.get("source_frame")
                if isinstance(source_frame, bool) or not isinstance(source_frame, int):
                    raise ValueError("portable view must identify its selected original source frame")
                evidence = portable_frames.get(source_frame)
                if not evidence or abs(t - evidence["time_sec"]) > 0.001 or view.get("original_full") != evidence["original_full"]:
                    raise ValueError("portable review view does not match hashed original frame evidence")
            roi = self._roi(view["roi"])
            row = {"id": vid, "time_sec": t, "roi": roi, "original": self._image(view["original"])}
            for key in ("original_full", "blender_render_full", "canny_comparison_full"):
                if key in view:
                    self._file(view[key])
            if "roi_polygons" in view:
                self._file(view["roi_mask"])
                row["roi_polygons"] = self._polygons(view["roi_polygons"])
            if stage == 2:
                row["canny_comparison"] = self._image(view["canny_comparison"])
                row["blender_render"] = self._image(view["blender_render"])
            else:
                if "candidate_edge_overlay" in view:
                    row["candidate_edge_overlay"] = self._image(view["candidate_edge_overlay"])
            rows.append(row)
        self._file(doc["production_asset"])
        out = {"version": version, "views": rows, "texture": self._image(doc["base_color"]), "source_video_availability": video_availability}
        if stage == 2:
            out["uv"] = self._uv(doc["uv"], mesh)
            if doc.get("material_preview"):
                out["material_preview"] = self._preview_materials(doc["material_preview"], mesh, doc["base_color"]["sha256"])
            if doc.get("check_zones"):
                out["check_zones"] = self._check_zones(doc["check_zones"], mesh, seen)
            self._boundary_shapes(doc["edge_shapes"])
            out["locks"] = {"uv": doc["uv"]["sha256"], "edge_shapes": doc["edge_shapes"]["sha256"]}
        else:
            if doc["uv"]["sha256"] != uv_hash or doc["edge_shapes"]["sha256"] != edge_hash:
                raise ValueError("stage 3 must preserve stage 2 UV and edge shapes")
            self._file(doc["uv"])
            self._boundary_shapes(doc["edge_shapes"])
            if doc.get("preview_pose"):
                out["preview_pose"] = self._preview_pose(doc["preview_pose"], mesh, geometry_hash)
            out["lighting"] = self._lighting(doc["lighting"], "reference_pose_display" if "preview_pose" in out else "native_display")
            self._file(doc["lighting_solution"])
            out["locks"] = {"lighting_solution": doc["lighting_solution"]["sha256"], "lighting_preview": doc["lighting"]["sha256"]}
        return out

    def _prepare(self, manifest):
        p = self.editor.path(manifest)
        if p.stat().st_size > MAX_UI:
            raise ValueError("manifest too large")
        content = p.read_bytes()
        j = json.loads(content.decode("utf-8-sig"))
        if j.get("schema") != SCHEMA:
            raise ValueError("invalid production manifest")
        run = _id(j["run_id"])
        _id(j["version"])
        mesh, stage1_data = self._geometry(j["geometry_review"])
        geom_hash = j["geometry_review"]["sha256"]
        fingerprints = {1: digest({"stage": 1, "run_id": run, "geometry_review_sha256": geom_hash})}
        stages = {1: stage1_data}
        if j.get("stage2"):
            doc = self._json(j["stage2"])
            stages[2] = self._stage(2, doc, mesh, geom_hash)
            fingerprints[2] = digest({"stage": 2, "run_id": run, "geometry_review_sha256": geom_hash, "candidate_sha256": j["stage2"]["sha256"]})
        if j.get("stage3"):
            if 2 not in stages:
                raise ValueError("stage 3 requires the selected stage 2 candidate")
            doc = self._json(j["stage3"])
            stages[3] = self._stage(3, doc, mesh, geom_hash, stages[2]["locks"]["uv"], stages[2]["locks"]["edge_shapes"])
            if doc["base_color"]["sha256"] != self._json(j["stage2"])["base_color"]["sha256"]:
                raise ValueError("stage 3 cannot change base color")
            fingerprints[3] = digest({"stage": 3, "run_id": run, "stage2": fingerprints[2], "candidate_sha256": j["stage3"]["sha256"]})
        result = {
            "manifest_version": j["version"],
            "manifest_sha256": hashlib.sha256(content).hexdigest(),
            "run_id": run,
            "fingerprints": fingerprints,
            "stages": stages,
            "geometry_review_sha256": geom_hash,
            "mesh": {
                "triangles": mesh["triangles"],
                "triangle_count": mesh["triangle_count"],
                "vertex_count": mesh["vertex_count"],
                **mesh["frames"]["neutral"],
                "frames": mesh["frames"],
            },
        }
        if len(canonical(result)) > MAX_UI:
            raise ValueError("aggregate review assets too large; use compact review crops")
        return result

    def open(self, manifest):
        result = self._prepare(manifest)
        versions = self.editor.path("production-versions")
        versions.mkdir(exist_ok=True)
        ledger_path = self.editor.path("production-versions/" + digest([result["run_id"], result["manifest_version"]]) + ".json")
        record = {"run_id": result["run_id"], "version": result["manifest_version"], "manifest_sha256": result["manifest_sha256"]}
        try:
            with ledger_path.open("x", encoding="utf8") as f:
                json.dump(record, f, ensure_ascii=False)
        except FileExistsError:
            if json.loads(ledger_path.read_text("utf8")) != record:
                raise ValueError("candidate version already exists with different content; publish a new version")
        self.active = result
        self.manifest = manifest
        self.manifest_sha = result["manifest_sha256"]
        return self._status(result)

    def _need(self):
        if not self.active:
            raise ValueError("open a production manifest first")
        prepared = self._prepare(self.manifest)
        if prepared["manifest_sha256"] != self.manifest_sha:
            raise ValueError("manifest changed in place; publish and open a new version")
        self.active = prepared
        return prepared

    def _approved(self, a):
        approved = {}
        directory = self.editor.path("production-reviews")
        for stage, key in a["fingerprints"].items():
            for path in directory.glob(f"{key}-*.json") if directory.is_dir() else ():
                try:
                    safe = self.editor.path(path.relative_to(self.editor.workspace).as_posix())
                    row = json.loads(safe.read_text("utf8"))
                    if (
                        row["schema"] == "FaceFit-production-review-v1"
                        and row["fingerprint"] == key
                        and row["run_id"] == a["run_id"]
                        and row["stage"] == stage
                        and row["decision"] == "approve"
                        and row["confirmed"] is True
                        and row["reviewer"] in ("human", "designated_verifier")
                    ):
                        approved[stage] = row
                        break
                except (KeyError, ValueError, OSError, TypeError):
                    continue
        for stage in (2, 3):
            if stage in approved and any(k not in approved for k in range(1, stage)):
                del approved[stage]
        return approved

    @staticmethod
    def _lock_assets(a, stage):
        if stage == 1:
            return {"geometry_review": a["geometry_review_sha256"]}
        return a["stages"].get(stage, {}).get("locks", {})

    def status(self):
        return self._status(self._need())

    def _status(self, a):
        approved = self._approved(a)
        return {
            "run_id": a["run_id"],
            "version": a["manifest_version"],
            "manifest_sha256": a["manifest_sha256"],
            "stages": {
                str(k): {
                    "available": k in a["fingerprints"],
                    "approved": k in approved,
                    "fingerprint": a["fingerprints"].get(k),
                    "frozen_if_approved": LOCKS.get(k, []),
                    "frozen_assets": self._lock_assets(a, k) if k in approved else {},
                    "version": a["stages"].get(k, {}).get("version"),
                    "source_video_availability": a["stages"].get(k, {}).get("source_video_availability"),
                }
                for k in range(1, 5)
            },
            "note": "Approval records are explicit reviewer declarations; no image metric or Agent proposal implies approval.",
        }

    def payload(self, embedded):
        a = self._need()
        status = self._status(a)
        return {
            "status": status,
            "mesh": a["mesh"],
            "stage_data": a["stages"],
            "embedded": embedded,
        }

    def html(self, embedded=False):
        data = canonical(self.payload(embedded)).decode("utf8").replace("<", "\\u003c")
        return Path(__file__).with_name("template_production.html").read_text("utf8").replace("__PRODUCTION_DATA__", data)

    def decision(self, stage, fingerprint, reviewer, decision, feedback="", confirmed=False, reference_selections=None):
        a = self._need()
        if stage not in (1, 2, 3) or a["fingerprints"].get(stage) != fingerprint:
            raise ValueError("stale or unavailable stage")
        if reviewer not in ("human", "designated_verifier") or decision not in ("feedback", "approve"):
            raise ValueError("explicit reviewer and decision required")
        if not isinstance(feedback, str) or len(feedback) > 5000:
            raise ValueError("feedback must be at most 5000 characters")
        approved = self._approved(a)
        if decision == "approve" and (confirmed is not True or any(k not in approved for k in range(1, stage))):
            raise ValueError("explicit approval and exact upstream locks required")
        if reference_selections is not None:
            if stage != 3 or not isinstance(reference_selections, list) or len(reference_selections) > 20:
                raise ValueError("invalid frame-selection feedback")
            valid = {v["id"] for v in a["stages"][3]["views"]}
            ids = set()
            for row in reference_selections:
                if set(row) != {"id", "state"} or row["id"] not in valid or row["id"] in ids or row["state"] not in ("use", "exclude", "undecided"):
                    raise ValueError("invalid or duplicate frame selection")
                ids.add(row["id"])
        record = {
            "schema": "FaceFit-production-review-v1",
            "run_id": a["run_id"],
            "manifest_sha256": a["manifest_sha256"],
            "stage": stage,
            "fingerprint": fingerprint,
            "reviewer": reviewer,
            "decision": decision,
            "confirmed": confirmed,
            "feedback": feedback,
            "reference_selections": reference_selections or [],
            "frozen": LOCKS[stage] if decision == "approve" else [],
            "frozen_assets": self._lock_assets(a, stage) if decision == "approve" else {},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        directory = self.editor.path("production-reviews")
        directory.mkdir(exist_ok=True)
        file = directory / f"{fingerprint}-{uuid4().hex}.json"
        with file.open("x", encoding="utf8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        return {"file": file.relative_to(self.editor.workspace).as_posix(), "status": self._status(a)}


def register_production(m, editor):
    p = ProductionReview(editor)
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    rw = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @m.resource(URI, name="FaceFit 四阶段审核", mime_type="text/html;profile=mcp-app", meta={"ui": {"prefersBorder": False}})
    def production_app() -> str:
        """Open the actual selected local candidate in the four-stage editor."""
        return p.html(embedded=True)

    @m.tool(meta={"ui": {"resourceUri": URI, "visibility": ["model", "app"]}, "ui/resourceUri": URI}, annotations=rw)
    def production_open(manifest: str) -> dict:
        """Open a workspace-relative immutable production manifest. New Agent iterations use a new version; no approval inferred."""
        return p.open(manifest)

    @m.tool(annotations=ro)
    def production_status() -> dict:
        """Read exact available candidates and explicit stage approval locks."""
        return p.status()

    @m.tool(annotations=ro)
    def production_current() -> dict:
        """Refresh a live MCP App with the current published candidate, after the Agent has opened the new manifest."""
        return p.payload(embedded=True)

    @m.tool(annotations=rw)
    def production_export_html(file: str) -> dict:
        """Export the current review as an offline HTML snapshot. The snapshot never claims to auto-refresh."""
        return editor.write_new(file, p.html())

    @m.tool(annotations=rw)
    def production_record_review(
        stage: int,
        fingerprint: str,
        reviewer: Literal["human", "designated_verifier"],
        decision: Literal["feedback", "approve"],
        feedback: str = "",
        confirmed: bool = False,
        reference_selections: list[dict] | None = None,
    ) -> dict:
        """Write an immutable review/feedback record. Approval requires explicit reviewer confirmation and the exact upstream candidate locks; this tool does not assess quality."""
        return p.decision(stage, fingerprint, reviewer, decision, feedback, confirmed, reference_selections)

    return p
