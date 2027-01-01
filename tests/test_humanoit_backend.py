"""Synthetic tests for the Humanoit backend adapter feeding FaceFit's own frontend."""
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from facefit_editor.checkzone_projection import DEFAULT_LAB_DIZENZO_POLICY
from facefit_editor.editor_server import Editor
from facefit_editor.humanoit_backend import (
    build_canny_comparison,
    build_stage1_geometry_review,
    encode_mesh_viewer,
    extract_clay_canny_rgba,
    publish_humanoit_candidate,
)
from facefit_editor.production import ProductionReview
from production_fixture import production_fixture


class TestHumanoitBackend(unittest.TestCase):
    def test_stage1_clay_canny_geometry_review_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig = np.full((96, 96, 3), [190, 165, 155], np.uint8)
            clay = np.zeros((96, 96, 3), np.uint8)
            clay[20:76, 24:72] = [180, 184, 190]
            canny_rgba = extract_clay_canny_rgba(clay)
            self.assertTrue(canny_rgba.startswith(b"\x89PNG\r\n\x1a\n"))
            arr = np.array(Image.open(io.BytesIO(canny_rgba)))
            self.assertEqual(arr.shape, (96, 96, 4))
            self.assertGreater(int((arr[:, :, 3] > 0).sum()), 100)

            verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
            tris = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.uint16)
            mv = encode_mesh_viewer({"neutral": verts}, tris)
            geo_ref = build_stage1_geometry_review(
                root,
                run_id="s1-only",
                version="g001",
                mesh_viewer=mv,
                views=[{"id": "front", "kind": "photo", "yaw": 0.0, "pitch": 5.0, "original_png": self._encode_png(orig), "clay_png": self._encode_png(clay)}],
            )
            res = publish_humanoit_candidate(
                root,
                run_id="s1-only",
                version="g001",
                geometry_review_path=geo_ref["path"],
                export_html_path="s1-review.html",
            )
            self.assertTrue(res["status"]["stages"]["1"]["available"])
            self.assertFalse(res["status"]["stages"]["2"]["available"])
            html = (root / "s1-review.html").read_text("utf8")
            self.assertIn("clayOpacitySlider", html)
            self.assertNotIn("729", html)

    def test_canny_comparison_and_publish_to_facefit_frontend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Reuse existing synthetic geometry/uv/edge/base_color fixture files
            base_manifest = production_fixture(root, version="v1", stage2=False, stage3=False)
            m = json.loads((root / base_manifest).read_text("utf8"))
            self.assertEqual(m["schema"], "FaceFit-production-v1")

            # Create two distinct synthetic source photos + matching Humanoit unlit renders
            src_a = np.full((128, 128, 3), [195, 168, 155], np.uint8)
            src_a[44:84, 36:92] = [238, 142, 148]  # equiluminant lip-like region
            ren_a = src_a.copy()
            ren_a[46:84, 36:92] = [238, 142, 148]  # slight 2px shift

            src_b = np.full((128, 128, 3), [190, 164, 150], np.uint8)
            src_b[30:55, 25:60] = [110, 88, 78]  # brow-like region
            ren_b = src_b.copy()

            (root / "orig-a.png").write_bytes(self._encode_png(src_a))
            (root / "orig-b.png").write_bytes(self._encode_png(src_b))

            comp_png, diag = build_canny_comparison(src_a, ren_a, policy=DEFAULT_LAB_DIZENZO_POLICY, roi=[0.1, 0.1, 0.8, 0.8])
            self.assertTrue(comp_png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(diag["mode"], "lab_dizenzo_bilateral")
            self.assertGreater(diag["target_edges"], 40)
            self.assertGreater(diag["f1"], 0.85)

            lights = {
                "schema": "FaceFit-preview-lights-v1",
                "coordinate_space": "native_display",
                "ambient": 0.25,
                "lights": [{"type": "directional", "vector": [-0.8, 0.35, 0.9], "energy": 0.85}],
            }

            result = publish_humanoit_candidate(
                root,
                run_id="humanoit-demo",
                version="h001",
                geometry_review_path="geometry.json",
                base_color_path="texture-v1.png",
                uv_path="uv.json",
                edge_shapes_path="edge-shapes.json",
                source_video_path="synthetic-video.dat",
                controls_snapshot={
                    "anatomy.left.lidFold": {"value": 85},
                    "anatomy.right.lidFold": {"value": 85},
                    "anatomy.left.philtrum": {"value": 90},
                    "anatomy.right.philtrum": {"value": 90},
                },
                views=[
                    {
                        "id": "front",
                        "time_sec": 1.0,
                        "roi": [0.15, 0.15, 0.7, 0.7],
                        "original_path": "orig-a.png",
                        "unlit_png": self._encode_png(ren_a),
                        "lit_png": self._encode_png(ren_a),
                    },
                    {
                        "id": "three_quarter",
                        "time_sec": 2.0,
                        "roi": [0.15, 0.15, 0.7, 0.7],
                        "original_path": "orig-b.png",
                        "unlit_png": self._encode_png(ren_b),
                        "lit_png": self._encode_png(ren_b),
                    },
                ],
                stage3_lights=lights,
                export_html_path="facefit-humanoit-review.html",
            )

            self.assertTrue((root / result["manifest"]["path"]).is_file())
            self.assertTrue((root / "facefit-humanoit-review.html").is_file())

            # Re-open cleanly in FaceFit's own ProductionReview frontend
            ed = Editor(root)
            prod = ProductionReview(ed)
            status = prod.open(result["manifest"]["path"])
            self.assertEqual(status["run_id"], "humanoit-demo")
            self.assertEqual(status["version"], "h001")
            self.assertTrue(status["stages"]["1"]["available"])
            self.assertTrue(status["stages"]["2"]["available"])
            self.assertTrue(status["stages"]["3"]["available"])
            self.assertFalse(status["stages"]["4"]["available"])
            html = prod.html(embedded=False)
            self.assertIn("FaceFit · 四阶段审核", html)
            self.assertIn("humanoit-demo", html)

    @staticmethod
    def _encode_png(arr: np.ndarray) -> bytes:
        import io
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return buf.getvalue()


if __name__ == "__main__":
    unittest.main()
