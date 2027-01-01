"""Humanoit backend adapter for FaceFit four-stage orthogonal review.

Treats Humanoit strictly as an execution/manipulation backend (semantic slider
controls + calibrated clay/unlit/realistic review captures) and publishes
immutable, SHA-256-verified FaceFit-production-v1 manifests for FaceFit's own
four-stage frontend (ui://facefit-production/review.html).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .checkzone_projection import DEFAULT_LAB_DIZENZO_POLICY, extract_edges, validate_canny_policy
from .editor_server import Editor
from .production import ProductionReview, canonical
from .skin_edges import DEFAULT_MASKED_LAB_POLICY, compare_aligned_skin, score_aligned_zones


def write_artifact(workspace: Path, rel_path: str, payload: bytes | dict[str, Any]) -> dict[str, str]:
    """Write an immutable workspace-relative artifact and return its FaceFit REF."""
    workspace = Path(workspace).resolve()
    dest = (workspace / rel_path).resolve()
    if not dest.is_relative_to(workspace):
        raise ValueError(f"artifact path escapes workspace: {rel_path}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = payload if isinstance(payload, bytes) else canonical(payload)
    if dest.exists():
        existing_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        new_sha = hashlib.sha256(raw).hexdigest()
        if existing_sha != new_sha:
            raise FileExistsError(f"immutable artifact already exists with different bytes: {rel_path}")
    else:
        dest.write_bytes(raw)
    return {
        "path": dest.relative_to(workspace).as_posix(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def ref_existing(workspace: Path, rel_path: str) -> dict[str, str]:
    """Hash an existing workspace-relative file into a FaceFit REF."""
    workspace = Path(workspace).resolve()
    p = (workspace / rel_path).resolve()
    if not p.is_relative_to(workspace) or not p.is_file():
        raise FileNotFoundError(f"workspace artifact not found: {rel_path}")
    return {
        "path": p.relative_to(workspace).as_posix(),
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }


def build_canny_comparison(
    original_rgb: np.ndarray,
    unlit_rgb: np.ndarray,
    policy: dict[str, Any] | None = None,
    roi: list[float] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Run symmetric Canny edge extraction on original & Humanoit unlit render.

    Returns (comparison_png_bytes, private_diagnostic_metrics).
    Metrics are kept strictly in the private verification record, never shown in
    the human review panel.
    """
    pol = policy or DEFAULT_LAB_DIZENZO_POLICY
    mode, lo, hi, kernel, sigma, radius = validate_canny_policy(pol)
    if original_rgb.shape[:2] != unlit_rgb.shape[:2]:
        h, w = original_rgb.shape[:2]
        unlit_rgb = np.array(Image.fromarray(unlit_rgb).resize((w, h), Image.Resampling.LANCZOS))

    src_edges = extract_edges(original_rgb, pol)
    ren_edges = extract_edges(unlit_rgb, pol)

    h, w = src_edges.shape
    mask = np.ones((h, w), dtype=bool)
    if roi is not None:
        rx, ry, rw, rh = roi
        x0 = max(0, int(round(rx * w)))
        y0 = max(0, int(round(ry * h)))
        x1 = min(w, int(round((rx + rw) * w)))
        y1 = min(h, int(round((ry + rh) * h)))
        mask[:] = False
        mask[y0:y1, x0:x1] = True

    a = src_edges & mask
    b = ren_edges & mask
    na, nb = int(a.sum()), int(b.sum())
    if na == 0:
        metrics = {"target_edges": na, "model_edges": nb, "target_recall": None, "reverse_precision": None, "f1": None}
    elif nb == 0:
        metrics = {"target_edges": na, "model_edges": nb, "target_recall": 0.0, "reverse_precision": None, "f1": 0.0}
    else:
        da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        recall = float((db[a] <= radius).mean())
        prec = float((da[b] <= radius).mean())
        f1 = 2.0 * recall * prec / (recall + prec) if (recall + prec) else 0.0
        metrics = {
            "target_edges": na,
            "model_edges": nb,
            "target_recall": round(recall, 5),
            "reverse_precision": round(prec, 5),
            "f1": round(f1, 5),
        }

    # Dimmed source base + Cyan (source edges) + Coral Red (Humanoit unlit edges) + White (exact overlap)
    canvas = (original_rgb.astype(np.float32) * 0.30).astype(np.uint8)
    canvas[a] = [65, 200, 255]
    canvas[b] = [255, 92, 82]
    canvas[a & b] = [255, 245, 190]

    buf = io.BytesIO()
    Image.fromarray(canvas).save(buf, format="PNG")
    return buf.getvalue(), {
        "canny_policy": pol,
        "mode": mode,
        "thresholds": [lo, hi],
        "gaussian": [*kernel, sigma],
        "radius_px": radius,
        "roi": roi,
        **metrics,
    }


def extract_clay_canny_rgba(
    clay_rgb: np.ndarray,
    *,
    low: int = 22,
    high: int = 58,
    sigma: float = 0.9,
    color: tuple[int, int, int] = (0, 245, 160),
) -> bytes:
    """Extract crisp clay contour edges as a transparent RGBA PNG for Stage-1 photo overlay."""
    gray = cv2.cvtColor(clay_rgb, cv2.COLOR_RGB2GRAY) if clay_rgb.ndim == 3 else clay_rgb
    blur = cv2.GaussianBlur(gray, (3, 3), sigma)
    edges = cv2.Canny(blur, low, high) > 0
    h, w = edges.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[edges, 0] = color[0]
    rgba[edges, 1] = color[1]
    rgba[edges, 2] = color[2]
    rgba[edges, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def encode_mesh_viewer(
    frames_xyz: dict[str, np.ndarray],
    triangles: np.ndarray,
) -> dict[str, Any]:
    """Encode centered, uniform-scaled float32 vertices/normals + uint16 triangles for WebGL preview."""
    if "neutral" not in frames_xyz:
        raise ValueError("frames_xyz must include 'neutral'")
    tris = np.asarray(triangles, dtype=np.uint16, order="C")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("triangles must have shape (F, 3)")
    base = np.asarray(frames_xyz["neutral"], dtype=np.float64)
    if base.ndim != 2 or base.shape[1] != 3 or len(base) > 65535:
        raise ValueError("vertices must have shape (V, 3) with V <= 65535")
    center = 0.5 * (base.max(axis=0) + base.min(axis=0))
    span = float(np.ptp(base, axis=0).max())
    scale = 1.65 / span if span > 1e-9 else 1.0

    def pack_frame(xyz: np.ndarray) -> dict[str, str]:
        v = (np.asarray(xyz, dtype=np.float64) - center) * scale
        f = v[tris]
        fn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        normals = np.zeros_like(v)
        for k in range(3):
            np.add.at(normals, tris[:, k], fn)
        normals /= np.maximum(1e-9, np.linalg.norm(normals, axis=1, keepdims=True))
        return {
            "vertices": base64.b64encode(np.asarray(v, dtype="<f4", order="C").tobytes()).decode("ascii"),
            "normals": base64.b64encode(np.asarray(normals, dtype="<f4", order="C").tobytes()).decode("ascii"),
        }

    return {
        "vertex_count": int(len(base)),
        "triangle_count": int(len(tris)),
        "triangles": base64.b64encode(tris.astype("<u2", copy=False).tobytes()).decode("ascii"),
        "frames": {name: pack_frame(arr) for name, arr in frames_xyz.items()},
    }


def build_stage1_geometry_review(
    workspace: Path | str,
    *,
    run_id: str,
    version: str,
    mesh_viewer: dict[str, Any],
    views: list[dict[str, Any]],
    backend: str = "humanoit",
) -> dict[str, str]:
    """Write an immutable SHA-256-verified FaceFit-geometry-review-v1 artifact for Stage 1.

    Each view dict accepts:
      - id: view ID
      - kind: 'photo' or 'video' (default 'photo')
      - yaw / pitch: float degrees (default 0.0)
      - original_path (workspace-relative) or original_png (bytes)
      - clay_path (workspace-relative) or clay_png (bytes)
      - optional clay_canny_png (bytes); generated automatically via extract_clay_canny_rgba if omitted.
    """
    ws = Path(workspace).resolve()
    base_dir = f"candidates/{run_id}/stage1-{version}"
    rows: list[dict[str, Any]] = []
    for v in views:
        vid = v["id"]
        orig_ref = (
            write_artifact(ws, f"{base_dir}/views/{vid}-original.png", v["original_png"])
            if v.get("original_png") is not None
            else ref_existing(ws, v["original_path"])
        )
        clay_ref = (
            write_artifact(ws, f"{base_dir}/views/{vid}-clay.png", v["clay_png"])
            if v.get("clay_png") is not None
            else ref_existing(ws, v["clay_path"])
        )
        if v.get("clay_canny_png") is not None:
            canny_png = v["clay_canny_png"]
        else:
            clay_rgb = np.array(Image.open(ws / clay_ref["path"]).convert("RGB"))
            canny_png = extract_clay_canny_rgba(clay_rgb)
        canny_ref = write_artifact(ws, f"{base_dir}/views/{vid}-clay-canny.png", canny_png)
        rows.append({
            "id": vid,
            "kind": v.get("kind", "photo"),
            "yaw": round(float(v.get("yaw", 0.0)), 2),
            "pitch": round(float(v.get("pitch", 0.0)), 2),
            "original": orig_ref,
            "clay_render": clay_ref,
            "clay_canny": canny_ref,
        })
    doc = {
        "schema": "FaceFit-geometry-review-v1",
        "version": version,
        "backend": backend,
        "mesh_viewer": mesh_viewer,
        "views": rows,
    }
    return write_artifact(ws, f"{base_dir}/geometry-{version}.json", doc)


def _png_bytes(arr: np.ndarray, mode: str | None = None) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def build_stage2_check_zones(
    workspace: Path | str,
    *,
    run_id: str,
    version: str,
    triangles_sha256: str,
    zones_def: list[dict[str, Any]],
    views_skin: list[dict[str, Any]],
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build immutable FaceFit-stage-checkzones-v1 aligned skin BaseColor evidence.

    Each item in `views_skin` provides:
      - id: view ID matching Stage 2 view
      - original_rgb: HxWx3 uint8 array
      - skin_rgba: HxWx4 uint8 skin-only emission RGBA (non-skin meshes depth-occluded)
      - visible_skin: HxW bool mask (frozen skin material visibility)
      - frozen_coverage: HxW bool mask (frozen geometry coverage; validated == skin_rgba[:,:,3]==255)
      - optional source_visibility: HxW bool mask (externally reviewed unoccluded photo pixels)
      - zone_masks: dict[zone_id, HxW bool mask] projected from frozen 3D Check Zones
    """
    ws = Path(workspace).resolve()
    pol = policy or DEFAULT_MASKED_LAB_POLICY
    radius_px = float(pol.get("radius_px", 3.0))
    cz_dir = f"candidates/{run_id}/{version}/checkzones"

    zones_out = [
        {
            "id": z["id"],
            "label": z.get("label") or z["id"],
            "triangle_ids": [int(i) for i in z["triangle_ids"]],
            "abstain": bool(z.get("abstain", z["id"].startswith("ear"))),
        }
        for z in zones_def
    ]
    abstain_prefixes = tuple(z["id"] for z in zones_out if z["abstain"])

    views_out = []
    summary_rows = []
    for item in views_skin:
        vid = item["id"]
        orig_rgb = np.asarray(item["original_rgb"], dtype=np.uint8)
        skin_rgba = np.asarray(item["skin_rgba"], dtype=np.uint8)
        vis_skin = np.asarray(item["visible_skin"], dtype=bool)
        frozen_cov = np.asarray(item["frozen_coverage"], dtype=bool)
        src_vis = np.asarray(item["source_visibility"], dtype=bool) if item.get("source_visibility") is not None else None
        zone_masks = item["zone_masks"]

        a, b, support, gradient = compare_aligned_skin(
            orig_rgb, skin_rgba, vis_skin, frozen_cov, source_visibility=src_vis, policy=pol
        )
        scored = score_aligned_zones(
            a, b, support, gradient, zone_masks, radius_px=radius_px, abstain_prefixes=abstain_prefixes
        )

        # Render dimmed aligned-support comparison image (zero non-skin/hole edges!)
        comp = np.zeros_like(orig_rgb)
        comp[support] = (orig_rgb[support].astype(np.float32) * 0.28).astype(np.uint8)
        comp[a] = [65, 200, 255]
        comp[b] = [255, 92, 82]
        comp[a & b] = [255, 245, 190]

        support_ref = write_artifact(ws, f"{cz_dir}/{vid}-support.png", _png_bytes(support.astype(np.uint8) * 255, "L"))
        skin_ref = write_artifact(ws, f"{cz_dir}/{vid}-skin-unlit.png", _png_bytes(skin_rgba, "RGBA"))
        canny_ref = write_artifact(ws, f"{cz_dir}/{vid}-aligned-canny.png", _png_bytes(comp, "RGB"))

        regions_out = []
        for z in zones_out:
            zid = z["id"]
            zmask = np.asarray(zone_masks[zid], dtype=bool)
            restricted = support & gradient & zmask
            mref = write_artifact(ws, f"{cz_dir}/{vid}-zone-{zid}.png", _png_bytes(restricted.astype(np.uint8) * 255, "L"))
            zinfo = scored["zones"][zid]
            regions_out.append({
                "zone": zid,
                "mask": mref,
                "status": zinfo["status"],
                "metrics": {
                    "support_pixels": zinfo["support_pixels"],
                    "target_edges": zinfo["target_edges"],
                    "model_edges": zinfo["model_edges"],
                    "target_recall": zinfo["target_recall"],
                    "reverse_precision": zinfo["reverse_precision"],
                    "f1": zinfo["f1"],
                },
            })
        views_out.append({
            "id": vid,
            "support_mask": support_ref,
            "skin_render": skin_ref,
            "aligned_canny": canny_ref,
            "macro_active_zones": scored["macro_active_zones"],
            "regions": regions_out,
        })
        summary_rows.append({"view_id": vid, **scored})

    # Aggregate per-zone macro across all frames
    per_zone_macro: dict[str, dict[str, Any]] = {}
    for z in zones_out:
        zid = z["id"]
        if z["abstain"]:
            per_zone_macro[zid] = {"status": "pending_occlusion", "target_recall": None, "reverse_precision": None, "f1": None}
            continue
        rs = [r["zones"][zid]["target_recall"] for r in summary_rows if r["zones"][zid]["target_recall"] is not None]
        ps = [r["zones"][zid]["reverse_precision"] for r in summary_rows if r["zones"][zid]["reverse_precision"] is not None]
        fs = [r["zones"][zid]["f1"] for r in summary_rows if r["zones"][zid]["f1"] is not None]
        per_zone_macro[zid] = {
            "status": "diagnostic_unconfirmed" if fs else "insufficient_support",
            "frames_scored": len(fs),
            "target_recall": round(float(np.mean(rs)), 5) if rs else None,
            "reverse_precision": round(float(np.mean(ps)), 5) if ps else None,
            "f1": round(float(np.mean(fs)), 5) if fs else None,
        }

    doc = {
        "schema": "FaceFit-stage-checkzones-v1",
        "benchmark": "FaceFit-skin-basecolor-v002-aligned",
        "triangles_sha256": triangles_sha256,
        "skin_only": True,
        "edge_mode": pol.get("mode", "masked_lab_dizenzo"),
        "canny_policy": pol,
        "official_score": None,
        "approval": False,
        "zones": zones_out,
        "views": views_out,
    }
    cz_ref = write_artifact(ws, f"{cz_dir}/checkzones-{version}.json", doc)
    diag = {
        "benchmark": doc["benchmark"],
        "edge_mode": doc["edge_mode"],
        "official_score": None,
        "approval": False,
        "per_zone_macro": per_zone_macro,
        "views": summary_rows,
    }
    return cz_ref, diag


def publish_humanoit_candidate(
    workspace: Path | str,
    *,
    run_id: str,
    version: str,
    geometry_review_path: str,
    base_color_path: str | None = None,
    uv_path: str | None = None,
    edge_shapes_path: str | None = None,
    views: list[dict[str, Any]] | None = None,
    controls_snapshot: dict[str, Any] | None = None,
    source_video_path: str | None = None,
    source_video_reference_path: str | None = None,
    canny_policy: dict[str, Any] | None = None,
    check_zones_ref: dict[str, str] | None = None,
    check_zones_diagnostics: dict[str, Any] | None = None,
    stage3_lights: dict[str, Any] | None = None,
    stage3_lighting_solution: dict[str, Any] | None = None,
    export_html_path: str | None = None,
) -> dict[str, Any]:
    """Package Humanoit backend renders into a strict FaceFit-production-v1 manifest.

    Each item in `views` must contain:
      - id: view ID (e.g. 'front', 'three_quarter', 'left')
      - time_sec: float timestamp
      - roi: [x, y, w, h] normalized
      - original_path: workspace-relative path to source photo/frame PNG/JPEG
      - unlit_png: bytes (or unlit_path: workspace-relative path) from Humanoit review_capture(mode='unlit')
      - optional lit_png / lit_path: Stage 3 Humanoit realistic light-probe render
      - optional source_frame / original_full_path (when using portable source_video_reference)
      - optional capture_meta: dict returned by humanoit_review_capture
    """
    ws = Path(workspace).resolve()
    geo_ref = ref_existing(ws, geometry_review_path)
    cand_dir = f"candidates/{run_id}/{version}"
    state_doc = {
        "schema": "FaceFit-humanoit-backend-state-v1",
        "backend": "humanoit",
        "run_id": run_id,
        "version": version,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "controls": controls_snapshot or {},
    }
    asset_ref = write_artifact(ws, f"{cand_dir}/humanoit-state.json", state_doc)

    manifest_doc: dict[str, Any] = {
        "schema": "FaceFit-production-v1",
        "run_id": run_id,
        "version": version,
        "geometry_review": geo_ref,
    }
    stage2_ref = None
    verification_ref = None

    if views is not None:
        if (source_video_path is None) == (source_video_reference_path is None):
            raise ValueError("provide exactly one of source_video_path or source_video_reference_path")
        if not 2 <= len(views) <= 20:
            raise ValueError("two to twenty views are required by FaceFit-stage-candidate-v1")
        if not (base_color_path and uv_path and edge_shapes_path):
            raise ValueError("base_color_path, uv_path, and edge_shapes_path are required when publishing Stage 2 views")

        pol = canny_policy or DEFAULT_LAB_DIZENZO_POLICY
        base_color_ref = ref_existing(ws, base_color_path)
        uv_ref = ref_existing(ws, uv_path)
        edge_shapes_ref = ref_existing(ws, edge_shapes_path)
        video_field = (
            {"source_video": ref_existing(ws, source_video_path)}
            if source_video_path is not None
            else {"source_video_reference": ref_existing(ws, source_video_reference_path)}
        )

        stage2_views: list[dict[str, Any]] = []
        stage3_views: list[dict[str, Any]] = []
        diag_rows: list[dict[str, Any]] = []

        for v in views:
            vid = v["id"]
            t = float(v["time_sec"])
            roi = list(v["roi"])
            orig_ref = ref_existing(ws, v["original_path"])
            orig_rgb = np.array(Image.open(ws / orig_ref["path"]).convert("RGB"))

            if "unlit_png" in v and v["unlit_png"] is not None:
                unlit_ref = write_artifact(ws, f"{cand_dir}/views/{vid}-unlit.png", v["unlit_png"])
            else:
                unlit_ref = ref_existing(ws, v["unlit_path"])
            unlit_rgb = np.array(Image.open(ws / unlit_ref["path"]).convert("RGB"))

            canny_png, metrics = build_canny_comparison(orig_rgb, unlit_rgb, policy=pol, roi=roi)
            canny_ref = write_artifact(ws, f"{cand_dir}/views/{vid}-canny.png", canny_png)

            s2_row: dict[str, Any] = {
                "id": vid,
                "time_sec": t,
                "roi": roi,
                "original": orig_ref,
                "canny_comparison": canny_ref,
                "blender_render": unlit_ref,
            }
            s3_row: dict[str, Any] = {
                "id": vid,
                "time_sec": t,
                "roi": roi,
                "original": orig_ref,
            }
            if "source_frame" in v:
                s2_row["source_frame"] = int(v["source_frame"])
                s3_row["source_frame"] = int(v["source_frame"])
            if "original_full_path" in v:
                full_ref = ref_existing(ws, v["original_full_path"])
                s2_row["original_full"] = full_ref
                s3_row["original_full"] = full_ref

            if v.get("lit_png") is not None:
                lit_ref = write_artifact(ws, f"{cand_dir}/views/{vid}-lit.png", v["lit_png"])
                lit_rgb = np.array(Image.open(ws / lit_ref["path"]).convert("RGB"))
                lit_overlay_png, _ = build_canny_comparison(orig_rgb, lit_rgb, policy=pol, roi=roi)
                s3_row["candidate_edge_overlay"] = write_artifact(ws, f"{cand_dir}/views/{vid}-lit-edges.png", lit_overlay_png)
            elif v.get("lit_path"):
                lit_ref = ref_existing(ws, v["lit_path"])
                lit_rgb = np.array(Image.open(ws / lit_ref["path"]).convert("RGB"))
                lit_overlay_png, _ = build_canny_comparison(orig_rgb, lit_rgb, policy=pol, roi=roi)
                s3_row["candidate_edge_overlay"] = write_artifact(ws, f"{cand_dir}/views/{vid}-lit-edges.png", lit_overlay_png)

            stage2_views.append(s2_row)
            stage3_views.append(s3_row)
            diag_rows.append({
                "view_id": vid,
                "unlit_sha256": unlit_ref["sha256"],
                "capture_meta": v.get("capture_meta"),
                "canny_diagnostics": metrics,
            })

        verification_ref = write_artifact(
            ws,
            f"{cand_dir}/verification-record.json",
            {
                "schema": "FaceFit-humanoit-verification-v1",
                "backend": "humanoit",
                "run_id": run_id,
                "version": version,
                "canny_policy": pol,
                "views": diag_rows,
                **({"check_zones_diagnostics": check_zones_diagnostics} if check_zones_diagnostics is not None else {}),
                "human_approval_required": True,
            },
        )

        common = {
            "schema": "FaceFit-stage-candidate-v1",
            "version": version,
            "geometry_review_sha256": geo_ref["sha256"],
            **video_field,
            "production_asset": asset_ref,
            "base_color": base_color_ref,
            "uv": uv_ref,
            "edge_shapes": edge_shapes_ref,
            "verification_record": verification_ref,
        }

        stage2_doc = {
            **common,
            "stage": 2,
            "render_mode": "unlit_base_color",
            "canny_mode": "unlit_material_vs_video",
            **({"check_zones": check_zones_ref} if check_zones_ref is not None else {}),
            "views": stage2_views,
        }
        stage2_ref = write_artifact(ws, f"{cand_dir}/stage2-{version}.json", stage2_doc)
        manifest_doc["stage2"] = stage2_ref

        if stage3_lights is not None:
            light_ref = write_artifact(ws, f"{cand_dir}/lights-{version}.json", stage3_lights)
            sol_doc = stage3_lighting_solution or {
                "schema": "FaceFit-humanoit-lighting-solution-v1",
                "backend": "humanoit",
                "preview_lights": stage3_lights,
                "status": "pending_human_review",
            }
            sol_ref = write_artifact(ws, f"{cand_dir}/lighting-solution-{version}.json", sol_doc)
            stage3_doc = {
                **common,
                "stage": 3,
                "views": stage3_views,
                "lighting": light_ref,
                "lighting_solution": sol_ref,
            }
            manifest_doc["stage3"] = write_artifact(ws, f"{cand_dir}/stage3-{version}.json", stage3_doc)

    manifest_ref = write_artifact(ws, f"{cand_dir}/manifest-{version}.json", manifest_doc)

    # Validate immediately against FaceFit's own ProductionReview frontend contract
    editor = Editor(ws)
    review = ProductionReview(editor)
    status = review.open(manifest_ref["path"])
    html_out = None
    if export_html_path:
        editor.write_new(export_html_path, review.html(embedded=False))
        html_out = export_html_path

    return {
        "manifest": manifest_ref,
        "stage2": stage2_ref,
        "stage3": manifest_doc.get("stage3"),
        "production_asset": asset_ref,
        "verification_record": verification_ref,
        "status": status,
        "exported_html": html_out,
    }


class HumanoitBackendClient:
    """Async MCP stdio client controlling a local Humanoit editor as a backend."""

    def __init__(
        self,
        server_script: Path | str,
        editor_origin: str = "http://localhost:5848",
        *,
        node_bin: str = "node",
        profile: str | None = None,
        env: dict[str, str] | None = None,
    ):
        self.server_script = str(Path(server_script).resolve())
        self.editor_origin = editor_origin.rstrip("/")
        self.node_bin = node_bin
        self.profile = profile
        self.env = env
        self._stack = AsyncExitStack()
        self.session: ClientSession | None = None

    async def __aenter__(self) -> "HumanoitBackendClient":
        args = [self.server_script, self.editor_origin]
        if self.profile:
            args.append(f"--profile={self.profile}")
        params = StdioServerParameters(command=self.node_bin, args=args, env=self.env)
        read_stream, write_stream = await self._stack.enter_async_context(stdio_client(params))
        self.session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await self.session.initialize()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self._stack.aclose()
        self.session = None

    async def call_raw(self, tool_name: str, arguments: dict[str, Any] | None = None):
        if self.session is None:
            raise RuntimeError("HumanoitBackendClient is not connected")
        res = await self.session.call_tool(tool_name, arguments or {})
        if res.isError:
            msg = res.content[0].text if res.content and hasattr(res.content[0], "text") else "Humanoit tool error"
            raise RuntimeError(f"{tool_name} failed: {msg}")
        return res

    async def pair(self, code: str, port: int | None = None) -> dict[str, Any]:
        args: dict[str, Any] = {"code": code}
        if port is not None:
            args["port"] = int(port)
        res = await self.call_raw("humanoit_pair", args)
        return res.structuredContent or {}

    async def inspect(self) -> dict[str, Any]:
        res = await self.call_raw("humanoit_inspect", {})
        return res.structuredContent or {}

    async def list_controls(self, query: str | None = None, ids: list[str] | None = None, limit: int = 128) -> list[dict[str, Any]]:
        args: dict[str, Any] = {"limit": limit}
        if query is not None:
            args["query"] = query
        if ids is not None:
            args["ids"] = ids
        res = await self.call_raw("humanoit_list_controls", args)
        return list((res.structuredContent or {}).get("controls", []))

    async def set_controls(self, changes: list[dict[str, Any]]) -> dict[str, Any]:
        res = await self.call_raw("humanoit_set_controls", {"changes": changes})
        return res.structuredContent or {}

    async def measurements(self) -> dict[str, Any]:
        res = await self.call_raw("humanoit_measurements", {})
        return res.structuredContent or {}

    async def review_capture(self, **kwargs: Any) -> tuple[bytes, dict[str, Any]]:
        """Invoke humanoit_review_capture and return (png_bytes, verified_metadata)."""
        res = await self.call_raw("humanoit_review_capture", kwargs)
        meta = dict(res.structuredContent or {})
        img_item = next((c for c in res.content if getattr(c, "type", None) == "image"), None)
        if img_item is None:
            raise RuntimeError("humanoit_review_capture returned no PNG image")
        png_bytes = base64.b64decode(img_item.data)
        actual_sha = hashlib.sha256(png_bytes).hexdigest()
        if meta.get("sha256") and meta["sha256"] != actual_sha:
            raise ValueError("humanoit_review_capture SHA-256 mismatch")
        meta["sha256"] = actual_sha
        return png_bytes, meta

    async def snapshot_controls(self, queries: tuple[str, ...] = ("face.", "anatomy.", "appearance.", "skin.", "expression.")) -> dict[str, Any]:
        """Collect current values of semantic face/anatomy/appearance sliders."""
        collected: dict[str, Any] = {}
        for q in queries:
            for c in await self.list_controls(query=q, limit=128):
                collected[c["id"]] = {"value": c["value"], "unit": c.get("unit", ""), "group": c.get("group", "")}
        return collected
