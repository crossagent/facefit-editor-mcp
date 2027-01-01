"""Synthetic multi-pose unit tests for Stage 3 stationary room lighting solver."""
import unittest
import numpy as np

from facefit_editor.lighting_solver import (
    direction_from_az_el,
    evaluate_lambert_rig,
    solve_stationary_room_light,
    srgb_to_linear,
    linear_luminance,
)


class TestLightingSolver(unittest.TestCase):
    def test_recovers_stationary_key_direction_and_detects_reversal(self):
        rng = np.random.default_rng(42)
        true_params = [42.0, 22.0, 0.22, 0.60, 0.18]
        samples = []
        for idx, yaw_deg in enumerate((-25.0, 0.0, 20.0)):
            # Front-facing hemisphere normals in Three.js camera space (+Z toward viewer)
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

    def test_srgb_linear_monotonic(self):
        lin = srgb_to_linear(np.array([[0, 0, 0], [128, 128, 128], [255, 255, 255]], dtype=np.uint8))
        y = linear_luminance(lin)
        self.assertAlmostEqual(float(y[0]), 0.0, places=5)
        self.assertTrue(0.18 < float(y[1]) < 0.25)
        self.assertAlmostEqual(float(y[2]), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
