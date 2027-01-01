import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from facefit_editor.gnm_humanoit_bridge import (
    arkit_weights_to_activations,
    build_control_batch,
    gnm_eye_rotations_to_arkit_gaze,
    kabsch_se3,
    se3_matrix,
    world_delta_to_bone_euler_zyx_deg,
)


class TestGnmHumanoitBridge(unittest.TestCase):
    def test_bone_euler_zyx_roundtrip(self):
        # Simulate Humanoit neck_01 tilted bind frame and arbitrary world head turn.
        R_bind = Rotation.from_euler("xyz", [12.4, -5.0, 88.0], degrees=True).as_matrix()
        R_delta = Rotation.from_euler("xyz", [-18.5, 22.0, 7.5], degrees=True).as_matrix()
        ex, ey, ez = world_delta_to_bone_euler_zyx_deg(R_delta, R_bind)
        # Reconstruct Three.js Euler(ex, ey, ez, 'ZYX') => Rz @ Ry @ Rx
        R_local = Rotation.from_euler("ZYX", [ez, ey, ex], degrees=True).as_matrix()
        R_world_rec = R_bind @ R_local
        R_world_ref = R_delta @ R_bind
        np.testing.assert_allclose(R_world_rec, R_world_ref, atol=1e-10)

    def test_camera_exact_se3_projection_invariance(self):
        rng = np.random.default_rng(7)
        pts_gnm = rng.normal(size=(40, 3)) * 0.1 + np.array([0.0, 0.28, 0.08])
        R_align = Rotation.from_euler("xyz", [-2.3, 0.6, 0.1], degrees=True).as_matrix()
        t_align = np.array([0.001, 1.28, -0.01])
        T_gnm_to_hm = se3_matrix(R_align, t_align)
        pts_hm = pts_gnm @ R_align.T + t_align

        R_head = Rotation.from_euler("xyz", [-15.0, 28.0, -6.0], degrees=True).as_matrix()
        t_head = np.array([0.03, -0.06, 0.55])
        T_head_gnm = se3_matrix(R_head, t_head)
        pts_gnm_posed = pts_gnm @ R_head.T + t_head

        w2c_gnm = se3_matrix(Rotation.from_euler("xyz", [5.0, -3.0, 1.0], degrees=True).as_matrix(), np.array([0.02, 0.01, 0.2]))
        w2c_hm = w2c_gnm @ T_head_gnm @ np.linalg.inv(T_gnm_to_hm)

        K = np.array([[2200.0, 0.0, 1080.0], [0.0, 2200.0, 1440.0], [0.0, 0.0, 1.0]])
        cam_gnm = (w2c_gnm[:3, :3] @ pts_gnm_posed.T + w2c_gnm[:3, 3:4]).T
        cam_hm = (w2c_hm[:3, :3] @ pts_hm.T + w2c_hm[:3, 3:4]).T
        uv_gnm = (K @ cam_gnm.T).T
        uv_gnm = uv_gnm[:, :2] / uv_gnm[:, 2:3]
        uv_hm = (K @ cam_hm.T).T
        uv_hm = uv_hm[:, :2] / uv_hm[:, 2:3]
        np.testing.assert_allclose(uv_hm, uv_gnm, atol=1e-9)

    def test_eye_gaze_sign_conventions(self):
        # +rx = look down, +ry = look subject's left (Left Out, Right In)
        gaze = gnm_eye_rotations_to_arkit_gaze(
            np.radians([20.0, 16.0, 0.0]),
            np.radians([-15.0, -20.0, 0.0]),
        )
        self.assertAlmostEqual(gaze["eyeLookDownLeft"], 0.5, places=4)
        self.assertAlmostEqual(gaze["eyeLookOutLeft"], 0.4, places=4)
        self.assertAlmostEqual(gaze["eyeLookUpRight"], 0.5, places=4)
        self.assertAlmostEqual(gaze["eyeLookOutRight"], 0.5, places=4)
        self.assertEqual(gaze["eyeLookUpLeft"], 0.0)
        self.assertEqual(gaze["eyeLookInLeft"], 0.0)

    def test_activation_mapping_and_stale_reset(self):
        acts1 = arkit_weights_to_activations({"eyeBlinkLeft": 0.8, "jawOpen": 0.4, "mouthPucker": 0.5})
        self.assertAlmostEqual(acts1["activation.eyeBlinkL"], 0.8, places=4)
        self.assertAlmostEqual(acts1["activation.jawOpen"], 0.4, places=4)
        self.assertAlmostEqual(acts1["activation.mouthLipsPurseUL"], 0.5, places=4)
        self.assertNotIn("activation.browLateralL", acts1)

        acts2 = arkit_weights_to_activations({"mouthSmileLeft": 0.6})
        batch = build_control_batch(acts2, acts1)
        by_id = {c["id"]: c["value"] for c in batch}
        self.assertEqual(by_id["activation.eyeBlinkL"], 0.0)
        self.assertEqual(by_id["activation.jawOpen"], 0.0)
        self.assertAlmostEqual(by_id["activation.mouthCornerPullL"], 0.6, places=4)

    def test_kabsch_se3_exact(self):
        rng = np.random.default_rng(42)
        src = rng.normal(size=(30, 3))
        R_ref = Rotation.from_euler("xyz", [15.0, -25.0, 35.0], degrees=True).as_matrix()
        t_ref = np.array([0.5, -1.2, 0.8])
        dst = src @ R_ref.T + t_ref
        s, R, t = kabsch_se3(src, dst, allow_scale=False)
        self.assertEqual(s, 1.0)
        np.testing.assert_allclose(R, R_ref, atol=1e-10)
        np.testing.assert_allclose(t, t_ref, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
