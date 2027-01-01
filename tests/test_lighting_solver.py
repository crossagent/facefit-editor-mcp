"""Synthetic multi-pose unit tests for Stage 3 hybrid video lighting solver."""
import math
import unittest
import numpy as np

from facefit_editor.lighting_solver import (
    aggregate_corneal_catchlights,
    direction_from_az_el,
    estimate_corneal_catchlight_direction,
    evaluate_lambert_rig,
    linear_luminance,
    solve_albedo_free_ratio_light,
    solve_hybrid_video_lighting,
    solve_stationary_room_light,
    srgb_to_linear,
)


def _render_synthetic_eye(az_deg: float, el_deg: float, size: int = 128) -> np.ndarray:
    """Render a synthetic eye with bright white sclera (245), dark iris (32), and a pinpoint specular catchlight."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)  # bright white sclera!
    cy, cx = size / 2.0, size / 2.0
    r_iris = 18.0
    r_cornea = r_iris * 1.35
    yy, xx = np.mgrid[:size, :size]
    iris = ((xx - cx) ** 2 + (yy - cy) ** 2) <= r_iris ** 2
    img[iris] = 32  # dark brown/black iris

    # Place specular catchlight where corneal normal bisects L and V=(0,0,1)
    L = direction_from_az_el(az_deg, el_deg)
    H = L + np.array([0.0, 0.0, 1.0])
    H /= np.linalg.norm(H)
    px = cx + H[0] * r_cornea
    py = cy - H[1] * r_cornea
    spot = ((xx - px) ** 2 + (yy - py) ** 2) <= 2.0 ** 2
    img[spot] = 250
    return img


class TestLightingSolver(unittest.TestCase):
    def test_recovers_stationary_key_direction_and_detects_reversal(self):
        rng = np.random.default_rng(42)
        true_params = [42.0, 22.0, 0.22, 0.60, 0.18]
        samples = []
        for idx, yaw_deg in enumerate((-25.0, 0.0, 20.0)):
            n = rng.normal(size=(400, 3))
            n[:, 2] = np.abs(n[:, 2]) + 0.25
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            irr = evaluate_lambert_rig(true_params, n)
            rad = np.radians(yaw_deg)
            c, s = np.cos(rad), np.sin(rad)
            R_w2c = np.array([[c, 0.0, s], [0.0, -1.0, 0.0], [s, 0.0, -c]], dtype=np.float64)
            samples.append({"id": f"frame-{idx}", "n_cam": n, "irr": irr, "R_w2c": R_w2c})

        sol = solve_stationary_room_light(samples)
        cam = sol["camera_space_room_light"]
        self.assertAlmostEqual(cam["key_azimuth_deg"], 42.0, delta=0.5)
        self.assertAlmostEqual(cam["key_elevation_deg"], 22.0, delta=0.5)
        self.assertGreater(cam["global_shading_corr_r"], 0.999)
        self.assertLess(cam["reversed_key_corr_r"], 0.65)
        self.assertFalse(sol["approval"])
        self.assertIsNone(sol["official_score"])
        self.assertEqual(sol["preview_lights"]["schema"], "FaceFit-preview-lights-v1")
        self.assertEqual(len(sol["per_frame"]), 3)
        self.assertIn("humanoit_light_angle_deg", sol["per_frame"][0])

    def test_corneal_catchlight_ignores_white_sclera_and_recovers_exact_direction(self):
        eye_img = _render_synthetic_eye(az_deg=40.0, el_deg=20.0, size=128)
        obs = estimate_corneal_catchlight_direction(eye_img, apex_xy=(64.0, 64.0), eyeball_radius_px=34.0)
        self.assertIsNotNone(obs)
        self.assertAlmostEqual(obs["azimuth_deg"], 40.0, delta=3.5)
        self.assertAlmostEqual(obs["elevation_deg"], 20.0, delta=3.5)
        self.assertGreater(obs["contrast"], 150.0)

        agg = aggregate_corneal_catchlights([obs, obs])
        self.assertEqual(agg["count"], 2)
        self.assertAlmostEqual(agg["key_azimuth_deg"], obs["azimuth_deg"], places=2)

    def test_albedo_free_ratio_invariance_to_albedo_and_exposure_drift(self):
        rng = np.random.default_rng(7)
        lk = direction_from_az_el(38.0, 18.0)
        true_amb_ratio = 0.35
        # Wild spatially-varying skin albedo & blush per triangle + 40% exposure drift between frames!
        albedo = rng.uniform(0.25, 0.95, size=600)
        n_base = rng.normal(size=(600, 3))
        n_base[:, 2] = np.abs(n_base[:, 2]) + 0.30
        n_base /= np.linalg.norm(n_base, axis=1, keepdims=True)

        def rot_y(deg):
            r = math.radians(deg)
            return np.array([[math.cos(r), 0, math.sin(r)], [0, 1, 0], [-math.sin(r), 0, math.cos(r)]])

        def rot_x(deg):
            r = math.radians(deg)
            return np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])

        n1 = n_base @ rot_y(-22.0).T
        n2 = n_base @ (rot_x(18.0) @ rot_y(25.0)).T
        i1 = 1.00 * albedo * (true_amb_ratio + np.maximum(0.0, n1 @ lk))
        i2 = 1.42 * albedo * (true_amb_ratio + np.maximum(0.0, n2 @ lk))  # +42% exposure jump!
        lr = np.log(i2 / i1)

        out = solve_albedo_free_ratio_light([{"n1": n1, "n2": n2, "log_ratio": lr}])
        self.assertAlmostEqual(out["key_azimuth_deg"], 38.0, delta=0.5)
        self.assertAlmostEqual(out["key_elevation_deg"], 18.0, delta=0.5)
        self.assertAlmostEqual(out["ambient_to_key_ratio"], true_amb_ratio, delta=0.01)
        self.assertGreater(out["ratio_corr_r"], 0.999)
        self.assertLess(out["reversed_key_corr_r"], 0.50)

    def test_hybrid_video_lighting_locks_catchlight_direction_and_solves_ratio(self):
        eye1 = estimate_corneal_catchlight_direction(_render_synthetic_eye(41.0, 17.0), (64.0, 64.0), 34.0)
        eye2 = estimate_corneal_catchlight_direction(_render_synthetic_eye(42.0, 16.0), (64.0, 64.0), 34.0)
        rng = np.random.default_rng(11)
        lk = direction_from_az_el(41.5, 16.5)
        n1 = rng.normal(size=(300, 3)); n1[:, 2] = np.abs(n1[:, 2]) + 0.3; n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
        n2 = n1.copy(); n2[:, 0] = -n2[:, 0] * 0.5 + 0.35; n2 /= np.linalg.norm(n2, axis=1, keepdims=True)
        lr = np.log((0.40 + np.maximum(0.0, n2 @ lk)) / (0.40 + np.maximum(0.0, n1 @ lk)))
        R_id = np.diag([1.0, -1.0, -1.0])
        sol = solve_hybrid_video_lighting(
            [{"id": "f0", "R_w2c": R_id}],
            pair_samples=[{"n1": n1, "n2": n2, "log_ratio": lr}],
            catchlight_observations=[eye1, eye2],
        )
        self.assertEqual(sol["direction_source"], "corneal_catchlights")
        self.assertEqual(sol["energy_source"], "albedo_free_log_ratio")
        self.assertAlmostEqual(sol["camera_space_room_light"]["key_azimuth_deg"], 41.5, delta=3.5)
        self.assertAlmostEqual(sol["camera_space_room_light"]["key_elevation_deg"], 16.5, delta=3.5)
        self.assertFalse(sol["approval"])
        self.assertIsNone(sol["official_score"])
        self.assertIn("humanoit_light_angle_deg", sol["per_frame"][0])

    def test_srgb_linear_monotonic(self):
        lin = srgb_to_linear(np.array([[0, 0, 0], [128, 128, 128], [255, 255, 255]], dtype=np.uint8))
        y = linear_luminance(lin)
        self.assertAlmostEqual(float(y[0]), 0.0, places=5)
        self.assertTrue(0.18 < float(y[1]) < 0.25)
        self.assertAlmostEqual(float(y[2]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
