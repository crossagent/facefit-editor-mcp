"""Stage 3 video lighting inverse solver (Hybrid Corneal Catchlight + Albedo-Free Cross-Frame Ratio).

Provides three composable, cross-platform Stage 3 lighting estimators on top of
frozen Stage 1 3D geometry and multi-angle video frames:

1. `estimate_corneal_catchlight_direction` / `aggregate_corneal_catchlights`:
   Segments the dark iris disk (strictly excluding bright white sclera), locates
   the pinpoint mirror reflection inside the iris, and solves the reflected 3D
   light vector L = 2(N·V)N - V on a corneal sphere. Immune to skin beauty
   filters, blush, albedo errors, and softbox penumbra blur.
2. `solve_albedo_free_ratio_light`:
   Fits lighting parameters strictly from cross-frame log-luminance ratios
   log(I_2(u)/I_1(u)) on identical 3D surface triangles u, cancelling unknown
   skin albedo A(u) and per-pair exposure drift mathematically.
3. `solve_hybrid_video_lighting` (and legacy `solve_stationary_room_light`):
   Combines corneal catchlight direction locking (azimuth + elevation) with
   albedo-free cross-frame energy ratio fitting, per-frame world-space rig
   angle mapping, and a reversed-key orthogonality sanity check.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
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


def az_el_from_direction(vec: np.ndarray) -> tuple[float, float]:
    """Convert unit 3D vector in Three.js camera space to (azimuth_deg, elevation_deg)."""
    v = np.asarray(vec, dtype=np.float64)
    v = v / max(1e-9, float(np.linalg.norm(v)))
    az = math.degrees(math.atan2(v[0], v[2]))
    el = math.degrees(math.asin(float(np.clip(v[1], -1.0, 1.0))))
    return az, el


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


def estimate_corneal_catchlight_direction(
    image_rgb: np.ndarray,
    apex_xy: tuple[float, float],
    eyeball_radius_px: float,
    *,
    dark_iris_threshold: float = 82.0,
    cornea_to_iris_ratio: float = 1.35,
    min_contrast: float = 25.0,
) -> dict[str, Any] | None:
    """Detect primary corneal specular catchlight strictly inside the dark iris disk.

    Excludes bright sclera by segmenting the largest dark iris component around
    `apex_xy`, morphologically closing internal specular holes, eroding 1 px
    inward from the sclera border, and locating the local-contrast specular peak.
    Returns reflected 3D light direction in Three.js camera space, or None if invalid.
    """
    img = np.asarray(image_rgb)
    if img.ndim == 2:
        gray_full = img.astype(np.float32)
    elif img.ndim == 3 and img.shape[2] >= 3:
        gray_full = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32)
    else:
        raise ValueError("image_rgb must be HxW or HxWx3")

    ax, ay = float(apex_xy[0]), float(apex_xy[1])
    r_px = float(eyeball_radius_px)
    if r_px < 4.0:
        return None
    h, w = gray_full.shape
    hw = int(round(max(r_px * 2.2, 24.0)))
    x0, y0 = max(0, int(round(ax)) - hw), max(0, int(round(ay)) - hw)
    x1, y1 = min(w, int(round(ax)) + hw), min(h, int(round(ay)) + hw)
    if x1 - x0 < 9 or y1 - y0 < 9:
        return None

    crop = gray_full[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    in_search = ((xx - ax) ** 2 + (yy - ay) ** 2) <= (r_px * 0.72) ** 2
    dark = in_search & (crop < float(dark_iris_threshold))
    nlab, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
    if nlab <= 1:
        return None
    best_k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[best_k, cv2.CC_STAT_AREA]) < 16:
        return None

    iris_mask = labels == best_k
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    iris_filled = cv2.morphologyEx(iris_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close) > 0
    iris_inner = cv2.erode(iris_filled.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if not iris_inner.any():
        return None

    iy, ix = np.where(iris_filled)
    icx, icy = float(ix.mean()) + x0, float(iy.mean()) + y0
    r_iris = math.sqrt(len(ix) / math.pi)
    r_cornea_px = max(r_iris * float(cornea_to_iris_ratio), 1e-6)

    bg_med = cv2.medianBlur(np.clip(crop, 0, 255).astype(np.uint8), 7).astype(np.float32)
    prominence = (crop - bg_med) * iris_inner
    py_loc, px_loc = np.unravel_index(int(np.argmax(prominence)), prominence.shape)
    peak_contrast = float(prominence[py_loc, px_loc])
    if peak_contrast < float(min_contrast):
        return None

    # Sub-pixel prominence-weighted centroid inside a 5x5 neighborhood around peak
    wy0, wy1 = max(0, py_loc - 2), min(prominence.shape[0], py_loc + 3)
    wx0, wx1 = max(0, px_loc - 2), min(prominence.shape[1], px_loc + 3)
    patch = prominence[wy0:wy1, wx0:wx1]
    w_mask = patch >= (0.5 * peak_contrast)
    weights = np.where(w_mask, patch, 0.0)
    w_sum = float(weights.sum())
    py_grid, px_grid = np.mgrid[wy0:wy1, wx0:wx1]
    px_c = float((px_grid * weights).sum() / w_sum) + x0
    py_c = float((py_grid * weights).sum() / w_sum) + y0
    nx = float(np.clip((px_c - icx) / r_cornea_px, -0.88, 0.88))
    ny = float(np.clip(-(py_c - icy) / r_cornea_px, -0.88, 0.88))  # +Y up in camera space
    nz = math.sqrt(max(0.05, 1.0 - nx * nx - ny * ny))
    N = np.array([nx, ny, nz], dtype=np.float64)
    N /= np.linalg.norm(N)
    V = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    L = 2.0 * float(np.dot(N, V)) * N - V
    L /= np.linalg.norm(L)
    az, el = az_el_from_direction(L)
    return {
        "iris_center_xy": [round(icx, 2), round(icy, 2)],
        "iris_radius_px": round(r_iris, 2),
        "catchlight_xy": [round(px_c, 2), round(py_c, 2)],
        "contrast": round(peak_contrast, 2),
        "azimuth_deg": round(az, 2),
        "elevation_deg": round(el, 2),
        "light_dir_gl_cam": [round(float(v), 4) for v in L],
    }


def aggregate_corneal_catchlights(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Robustly aggregate multiple corneal catchlight measurements via median direction."""
    valid = [o for o in observations if o is not None and "azimuth_deg" in o and "elevation_deg" in o]
    if not valid:
        raise ValueError("at least one valid corneal catchlight observation is required")
    azs = np.array([float(o["azimuth_deg"]) for o in valid], dtype=np.float64)
    els = np.array([float(o["elevation_deg"]) for o in valid], dtype=np.float64)
    med_az = float(np.median(azs))
    med_el = float(np.median(els))
    L = direction_from_az_el(med_az, med_el)
    return {
        "count": len(valid),
        "key_azimuth_deg": round(med_az, 2),
        "key_elevation_deg": round(med_el, 2),
        "azimuth_std_deg": round(float(np.std(azs)), 2),
        "elevation_std_deg": round(float(np.std(els)), 2),
        "key_dir_gl_cam": [round(float(v), 4) for v in L],
        "observations": valid,
    }


def solve_albedo_free_ratio_light(
    pair_samples: list[dict[str, Any]],
    *,
    fixed_key_az_el: tuple[float, float] | None = None,
    elevation_bounds_deg: tuple[float, float] = (-25.0, 75.0),
) -> dict[str, Any]:
    """Solve lighting from cross-frame log-luminance ratios log(I_2(u)/I_1(u)).

    Each item in `pair_samples` provides matched 3D surface triangle pairs:
      - n1: (M, 3) unit normals in Three.js camera space in frame 1
      - n2: (M, 3) unit normals in Three.js camera space in frame 2
      - log_ratio: (M,) log(I_2(u)/I_1(u)) (median-centered per pair to remove exposure drift)
    When `fixed_key_az_el` is provided (e.g. from corneal catchlights), holds key
    direction fixed and solves strictly the 1-parameter ambient/key energy ratio.
    """
    if not pair_samples:
        raise ValueError("at least one cross-frame pair sample is required")
    n1_list, n2_list, y_list = [], [], []
    for item in pair_samples:
        a = np.asarray(item["n1"], dtype=np.float64)
        b = np.asarray(item["n2"], dtype=np.float64)
        lr = np.asarray(item["log_ratio"], dtype=np.float64).copy()
        if len(a) == 0 or len(a) != len(b) or len(a) != len(lr):
            raise ValueError("mismatched cross-frame pair sample arrays")
        lr -= float(np.median(lr))
        n1_list.append(a)
        n2_list.append(b)
        y_list.append(lr)
    N1 = np.vstack(n1_list)
    N2 = np.vstack(n2_list)
    Y = np.concatenate(y_list)
    if len(Y) < 16:
        raise ValueError("insufficient cross-frame triangle pairs")

    def pred(az: float, el: float, ratio_amb: float) -> np.ndarray:
        lk = direction_from_az_el(az, el)
        s1 = ratio_amb + np.maximum(0.0, N1 @ lk)
        s2 = ratio_amb + np.maximum(0.0, N2 @ lk)
        r = np.log(s2 / s1)
        return r - float(np.median(r))

    if fixed_key_az_el is not None:
        az_opt, el_opt = float(fixed_key_az_el[0]), float(fixed_key_az_el[1])
        res = least_squares(
            lambda p: pred(az_opt, el_opt, float(p[0])) - Y,
            x0=[0.35],
            bounds=([0.05], [4.0]),
        )
        r_amb = float(res.x[0])
    else:
        lo_el, hi_el = map(float, elevation_bounds_deg)
        res = least_squares(
            lambda p: pred(float(p[0]), float(p[1]), float(p[2])) - Y,
            x0=[20.0, 18.0, 0.35],
            bounds=([-85.0, lo_el, 0.05], [85.0, hi_el, 4.0]),
        )
        az_opt, el_opt, r_amb = [float(x) for x in res.x]

    p_solved = pred(az_opt, el_opt, r_amb)
    corr_solved = float(np.corrcoef(Y, p_solved)[0, 1]) if np.std(p_solved) > 1e-9 else 0.0
    rmse_solved = float(np.sqrt(np.mean((p_solved - Y) ** 2)))

    rev_az = -az_opt if abs(az_opt) > 15.0 else 55.0
    p_rev = pred(rev_az, el_opt, r_amb)
    corr_rev = float(np.corrcoef(Y, p_rev)[0, 1]) if np.std(p_rev) > 1e-9 else 0.0

    lk = direction_from_az_el(az_opt, el_opt)
    return {
        "pair_triangle_count": int(len(Y)),
        "direction_locked": fixed_key_az_el is not None,
        "key_azimuth_deg": round(az_opt, 2),
        "key_elevation_deg": round(el_opt, 2),
        "key_dir_gl_cam": [round(float(v), 4) for v in lk],
        "ambient_to_key_ratio": round(r_amb, 4),
        "ratio_corr_r": round(corr_solved, 4),
        "ratio_rmse": round(rmse_solved, 4),
        "reversed_key_corr_r": round(corr_rev, 4),
    }


def _map_per_frame_world_lights(
    frame_samples: list[dict[str, Any]],
    az_opt: float,
    el_opt: float,
    amb_opt: float,
    kkey_opt: float,
    kfill_opt: float,
    physical_elevation_clamp_deg: tuple[float, float],
) -> list[dict[str, Any]]:
    lk_cam = direction_from_az_el(az_opt, el_opt)
    rev_az = -az_opt if abs(az_opt) > 15.0 else 55.0
    p_lo, p_hi = map(float, physical_elevation_clamp_deg)
    per_frame: list[dict[str, Any]] = []
    for f in frame_samples:
        row: dict[str, Any] = {"id": str(f["id"])}
        if f.get("n_cam") is not None and f.get("irr") is not None:
            nf = np.asarray(f["n_cam"], dtype=np.float64)
            yf = np.asarray(f["irr"], dtype=np.float64)
            pf = evaluate_lambert_rig([az_opt, el_opt, amb_opt, kkey_opt, kfill_opt], nf)
            rf = float(np.corrcoef(yf, pf)[0, 1]) if np.std(yf) > 1e-9 and np.std(pf) > 1e-9 else 0.0
            row["sample_pixels"] = int(len(yf))
            row["shading_corr_r"] = round(rf, 4)
        if f.get("R_w2c") is not None:
            R = np.asarray(f["R_w2c"], dtype=np.float64).reshape(3, 3)
            L_w = R.T @ (CV_TO_GL_ROT @ lk_cam)
            L_w /= max(1e-9, float(np.linalg.norm(L_w)))
            az_w = math.degrees(math.atan2(L_w[0], L_w[2]))
            el_w = math.degrees(math.asin(float(np.clip(L_w[1], -1.0, 1.0))))
            phys_el = round(float(np.clip(el_w, p_lo, p_hi)), 1)
            row["key_world_dir"] = [round(float(x), 4) for x in L_w]
            row["humanoit_light_angle_deg"] = round(wrap_deg_180(az_w - HUMANOIT_BASE_KEY_AZ_DEG), 2)
            row["humanoit_key_elevation_deg"] = phys_el

            L_rev_w = R.T @ (CV_TO_GL_ROT @ direction_from_az_el(rev_az, el_opt))
            L_rev_w /= max(1e-9, float(np.linalg.norm(L_rev_w)))
            rev_az_w = math.degrees(math.atan2(L_rev_w[0], L_rev_w[2]))
            row["reverse_light_angle_deg"] = round(wrap_deg_180(rev_az_w - HUMANOIT_BASE_KEY_AZ_DEG), 2)
        per_frame.append(row)
    return per_frame


def solve_hybrid_video_lighting(
    frame_samples: list[dict[str, Any]],
    *,
    pair_samples: list[dict[str, Any]] | None = None,
    catchlight_observations: list[dict[str, Any]] | None = None,
    physical_elevation_clamp_deg: tuple[float, float] = (8.0, 45.0),
) -> dict[str, Any]:
    """Hybrid Stage 3 solver: corneal catchlight direction + albedo-free cross-frame ratio.

    1. When >= 2 valid corneal catchlights are supplied, locks exact key light
       (azimuth, elevation) from corneal mirror reflection (immune to skin/beauty bias).
    2. Fits ambient/key ratio via albedo-free cross-frame log-ratios (if `pair_samples`
       are provided) or multi-frame normal samples.
    3. Produces per-frame Humanoit world-space rig angles, reversed-key sanity metrics,
       and a `FaceFit-preview-lights-v1` WebGL preview rig.
    """
    if not frame_samples and not pair_samples:
        raise ValueError("provide frame_samples or pair_samples")

    catchlight_summary = None
    locked_az_el = None
    valid_cl = [o for o in (catchlight_observations or []) if o is not None]
    if len(valid_cl) >= 2:
        catchlight_summary = aggregate_corneal_catchlights(valid_cl)
        locked_az_el = (catchlight_summary["key_azimuth_deg"], catchlight_summary["key_elevation_deg"])

    ratio_summary = None
    if pair_samples:
        ratio_summary = solve_albedo_free_ratio_light(pair_samples, fixed_key_az_el=locked_az_el)
        az_opt = ratio_summary["key_azimuth_deg"]
        el_opt = ratio_summary["key_elevation_deg"]
        r_amb = ratio_summary["ambient_to_key_ratio"]
        kkey_opt = 1.0 / (1.0 + r_amb)
        amb_opt = r_amb * kkey_opt
        kfill_opt = 0.25 * kkey_opt
        corr_all = ratio_summary["ratio_corr_r"]
        corr_rev = ratio_summary["reversed_key_corr_r"]
        rmse_all = ratio_summary["ratio_rmse"]
        rmse_rev = None
        direction_source = "corneal_catchlights" if locked_az_el is not None else "albedo_free_log_ratio"
        energy_source = "albedo_free_log_ratio"
    else:
        # Fallback to multi-frame irradiance fit (locking direction if catchlights provided)
        all_n = np.vstack([np.asarray(f["n_cam"], dtype=np.float64) for f in frame_samples])
        all_y = np.concatenate([np.asarray(f["irr"], dtype=np.float64) for f in frame_samples])
        if locked_az_el is not None:
            az_opt, el_opt = locked_az_el
            res = least_squares(
                lambda p: evaluate_lambert_rig([az_opt, el_opt, p[0], p[1], p[2]], all_n) - all_y,
                x0=[0.30, 0.60, 0.15],
                bounds=([0.02, 0.02, 0.0], [2.0, 3.0, 1.5]),
            )
            amb_opt, kkey_opt, kfill_opt = [float(x) for x in res.x]
            direction_source = "corneal_catchlights"
        else:
            res = least_squares(
                lambda p: evaluate_lambert_rig(p, all_n) - all_y,
                x0=[0.0, 18.0, 0.30, 0.60, 0.15],
                bounds=([-85.0, -25.0, 0.02, 0.02, 0.0], [85.0, 75.0, 2.0, 3.0, 1.5]),
            )
            az_opt, el_opt, amb_opt, kkey_opt, kfill_opt = [float(x) for x in res.x]
            direction_source = "multi_frame_irradiance"
        pred_all = evaluate_lambert_rig([az_opt, el_opt, amb_opt, kkey_opt, kfill_opt], all_n)
        rev_az = -az_opt if abs(az_opt) > 15.0 else 55.0
        pred_rev = evaluate_lambert_rig([rev_az, el_opt, amb_opt, kkey_opt, kfill_opt], all_n)
        corr_all = float(np.corrcoef(all_y, pred_all)[0, 1])
        corr_rev = float(np.corrcoef(all_y, pred_rev)[0, 1])
        rmse_all = float(np.sqrt(np.mean((pred_all - all_y) ** 2)))
        rmse_rev = float(np.sqrt(np.mean((pred_rev - all_y) ** 2)))
        energy_source = "multi_frame_irradiance"

    lk_cam = direction_from_az_el(az_opt, el_opt)
    lf_cam = direction_from_az_el(-az_opt * 0.85, 10.0)
    per_frame = _map_per_frame_world_lights(
        frame_samples, az_opt, el_opt, amb_opt, kkey_opt, kfill_opt, physical_elevation_clamp_deg
    )

    p_lo, p_hi = map(float, physical_elevation_clamp_deg)
    lk_preview = direction_from_az_el(az_opt, float(np.clip(el_opt, p_lo, p_hi)))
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
        "direction_source": direction_source,
        "energy_source": energy_source,
        "corneal_catchlights": catchlight_summary,
        "albedo_free_ratio": ratio_summary,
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
            **({"reversed_key_rmse": round(rmse_rev, 4)} if rmse_rev is not None else {}),
        },
        "preview_lights": preview_lights,
        "per_frame": per_frame,
        "approval": False,
        "official_score": None,
    }


def solve_stationary_room_light(
    frame_samples: list[dict[str, Any]],
    *,
    elevation_bounds_deg: tuple[float, float] = (-25.0, 75.0),
    physical_elevation_clamp_deg: tuple[float, float] = (16.0, 34.0),
) -> dict[str, Any]:
    """Legacy entry point: solve stationary camera-space room light from multi-pose skin samples."""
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

    per_frame = _map_per_frame_world_lights(
        frame_samples, az_opt, el_opt, amb_opt, kkey_opt, kfill_opt, physical_elevation_clamp_deg
    )
    p_lo, p_hi = map(float, physical_elevation_clamp_deg)
    lk_preview = direction_from_az_el(az_opt, float(np.clip(el_opt, p_lo, p_hi)))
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
