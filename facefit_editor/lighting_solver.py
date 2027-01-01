"""Stage 3 stationary multi-angle room lighting inverse solver.

Estimates a single stationary camera-space lighting model (ambient + key + opposite fill)
jointly across multiple head poses by comparing linear photo luminance divided by frozen
Stage 2 unlit BaseColor against 3D facial skin surface normals. Includes a reversed-key
orthogonality check and world-space light mapping for Humanoit / WebGL preview rigs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

CV_TO_GL_ROT = np.diag([1.0, -1.0, -1.0])
HUMANOIT_BASE_KEY_AZ_DEG = math.degrees(math.atan2(-2.45, 3.25))  # -37.008 deg


def srgb_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert 8-bit sRGB [0..255] to linear light [0..1]."""
    x = np.asarray(rgb_u8, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_luminance(rgb_lin: np.ndarray) -> np.ndarray:
    """Rec.709 linear luminance."""
    return 0.2126 * rgb_lin[..., 0] + 0.7152 * rgb_lin[..., 1] + 0.0722 * rgb_lin[..., 2]


def direction_from_az_el(az_deg: float, el_deg: float) -> np.ndarray:
    """Unit direction in Three.js camera space (+X viewer right, +Y up, +Z toward camera)."""
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    return np.array(
        [math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)],
        dtype=np.float64,
    )


def wrap_deg_180(deg: float) -> float:
    """Wrap angle in degrees to [-180, 180)."""
    return ((float(deg) + 180.0) % 360.0) - 180.0


def evaluate_lambert_rig(params: np.ndarray | list[float], normals_gl_cam: np.ndarray) -> np.ndarray:
    """Evaluate ambient + directional key + gentle opposite fill irradiance."""
    az, el, amb, k_key, k_fill = [float(x) for x in params]
    lk = direction_from_az_el(az, el)
    lf = direction_from_az_el(-az * 0.85, 10.0)
    n = np.asarray(normals_gl_cam, dtype=np.float64)
    return amb + k_key * np.maximum(0.0, n @ lk) + k_fill * np.maximum(0.0, n @ lf)


def solve_stationary_room_light(
    frame_samples: list[dict[str, Any]],
    *,
    elevation_bounds_deg: tuple[float, float] = (-25.0, 75.0),
    physical_elevation_clamp_deg: tuple[float, float] = (16.0, 34.0),
) -> dict[str, Any]:
    """Solve one stationary camera-space room light jointly across multi-pose frames.

    Each item in `frame_samples` must provide:
      - id: frame identifier
      - n_cam: (N, 3) unit surface normals in Three.js camera space (+X right, +Y up, +Z toward cam)
      - irr: (N,) observed irradiance ratio (linear_photo_lum / linear_basecolor_lum)
      - optional R_w2c: (3, 3) OpenCV world-to-camera rotation matrix for world-space mapping
    """
    if not frame_samples:
        raise ValueError("at least one frame sample is required")
    all_n = np.vstack([np.asarray(f["n_cam"], dtype=np.float64) for f in frame_samples])
    all_y = np.concatenate([np.asarray(f["irr"], dtype=np.float64) for f in frame_samples])
    if len(all_n) < 16 or len(all_n) != len(all_y):
        raise ValueError("insufficient or mismatched normal/irradiance samples")

    lo_el, hi_el = map(float, elevation_bounds_deg)
    res = least_squares(
        lambda p: evaluate_lambert_rig(p, all_n) - all_y,
        x0=[0.0, 18.0, 0.30, 0.60, 0.15],
        bounds=([-85.0, lo_el, 0.02, 0.02, 0.0], [85.0, hi_el, 2.0, 3.0, 1.5]),
    )
    az_opt, el_opt, amb_opt, kkey_opt, kfill_opt = [float(x) for x in res.x]
    lk_cam = direction_from_az_el(az_opt, el_opt)
    lf_cam = direction_from_az_el(-az_opt * 0.85, 10.0)

    pred_all = evaluate_lambert_rig(res.x, all_n)
    corr_all = float(np.corrcoef(all_y, pred_all)[0, 1])
    rmse_all = float(np.sqrt(np.mean((pred_all - all_y) ** 2)))

    rev_az = -az_opt if abs(az_opt) > 15.0 else 55.0
    pred_rev = evaluate_lambert_rig([rev_az, el_opt, amb_opt, kkey_opt, kfill_opt], all_n)
    corr_rev = float(np.corrcoef(all_y, pred_rev)[0, 1])
    rmse_rev = float(np.sqrt(np.mean((pred_rev - all_y) ** 2)))

    p_lo, p_hi = map(float, physical_elevation_clamp_deg)
    per_frame: list[dict[str, Any]] = []
    for f in frame_samples:
        nf = np.asarray(f["n_cam"], dtype=np.float64)
        yf = np.asarray(f["irr"], dtype=np.float64)
        pf = evaluate_lambert_rig(res.x, nf)
        rf = float(np.corrcoef(yf, pf)[0, 1]) if np.std(yf) > 1e-9 and np.std(pf) > 1e-9 else 0.0
        row: dict[str, Any] = {
            "id": str(f["id"]),
            "sample_pixels": int(len(yf)),
            "shading_corr_r": round(rf, 4),
        }
        if f.get("R_w2c") is not None:
            R = np.asarray(f["R_w2c"], dtype=np.float64).reshape(3, 3)
            L_w = R.T @ (CV_TO_GL_ROT @ lk_cam)
            L_w /= max(1e-9, float(np.linalg.norm(L_w)))
            az_w = math.degrees(math.atan2(L_w[0], L_w[2]))
            el_w = math.degrees(math.asin(float(np.clip(L_w[1], -1.0, 1.0))))
            phys_el = round(float(np.clip(el_w if el_w >= p_lo else el_w + 24.0, p_lo, p_hi)), 1)
            row["key_world_dir"] = [round(float(x), 4) for x in L_w]
            row["humanoit_light_angle_deg"] = round(wrap_deg_180(az_w - HUMANOIT_BASE_KEY_AZ_DEG), 2)
            row["humanoit_key_elevation_deg"] = phys_el

            L_rev_w = R.T @ (CV_TO_GL_ROT @ direction_from_az_el(rev_az, el_opt))
            L_rev_w /= max(1e-9, float(np.linalg.norm(L_rev_w)))
            rev_az_w = math.degrees(math.atan2(L_rev_w[0], L_rev_w[2]))
            row["reverse_light_angle_deg"] = round(wrap_deg_180(rev_az_w - HUMANOIT_BASE_KEY_AZ_DEG), 2)
        per_frame.append(row)

    preview_el = float(np.clip(el_opt, p_lo, p_hi))
    lk_preview = direction_from_az_el(az_opt, preview_el)
    preview_lights = {
        "schema": "FaceFit-preview-lights-v1",
        "coordinate_space": "native_display",
        "ambient": round(float(np.clip(amb_opt / max(amb_opt + kkey_opt, 0.5) * 0.75, 0.25, 0.65)), 3),
        "lights": [
            {"type": "directional", "vector": [round(float(x), 4) for x in lk_preview], "energy": round(float(np.clip(kkey_opt * 1.15, 0.4, 2.0)), 3)},
            {"type": "directional", "vector": [round(float(x), 4) for x in lf_cam], "energy": round(float(np.clip(kfill_opt * 0.85, 0.15, 0.8)), 3)},
            {"type": "directional", "vector": [0.45, 0.35, -0.82], "energy": 0.28},
        ],
    }

    return {
        "schema": "FaceFit-stage3-lighting-solution-v1",
        "camera_space_room_light": {
            "key_azimuth_deg": round(az_opt, 2),
            "key_elevation_deg": round(el_opt, 2),
            "key_dir_gl_cam": [round(float(x), 4) for x in lk_cam],
            "fill_dir_gl_cam": [round(float(x), 4) for x in lf_cam],
            "ambient_term": round(amb_opt, 4),
            "key_term": round(kkey_opt, 4),
            "fill_term": round(kfill_opt, 4),
            "global_shading_corr_r": round(corr_all, 4),
            "global_shading_rmse": round(rmse_all, 4),
            "reversed_key_corr_r": round(corr_rev, 4),
            "reversed_key_rmse": round(rmse_rev, 4),
        },
        "preview_lights": preview_lights,
        "per_frame": per_frame,
        "approval": False,
        "official_score": None,
    }
