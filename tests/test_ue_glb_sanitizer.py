"""Synthetic unit tests for cross-platform UE5 GLB sanitizer."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from facefit_editor.ue_glb_sanitizer import pack_glb, parse_glb, sanitize_ue_glb


def _make_synthetic_multi_mesh_glb(path: Path) -> None:
    """Build a valid glTF 2.0 GLB with 2 skinned meshes sharing 2 bones & 2 ARKit morphs + 1 NPOT 768x768 PNG."""
    bin_buf = bytearray()

    def add_bv(raw: bytes) -> int:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        idx = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        return idx

    bvs = []
    accs = []

    def add_acc(arr: np.ndarray, comp_type: int, acc_type: str, with_minmax: bool = False) -> int:
        bv_idx = add_bv(np.ascontiguousarray(arr).tobytes())
        a = {"bufferView": bv_idx, "componentType": comp_type, "count": int(len(arr)), "type": acc_type}
        if with_minmax:
            a["min"] = np.asarray(arr, dtype=np.float64).min(axis=0).tolist()
            a["max"] = np.asarray(arr, dtype=np.float64).max(axis=0).tolist()
        idx = len(accs)
        accs.append(a)
        return idx

    # 2 meshes with 3 vertices each, 2 bones, 2 morph targets
    pos0 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    pos1 = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]], dtype="<f4")
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype="<f4")
    jnt = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype="<u1")
    wgt = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype="<f4")
    idx_arr = np.array([0, 1, 2], dtype="<u2")
    d_blink = np.array([[0, -0.01, 0], [0, -0.01, 0], [0, -0.01, 0]], dtype="<f4")
    d_jaw = np.array([[0, -0.02, 0], [0, -0.02, 0], [0, -0.02, 0]], dtype="<f4")
    ibm = np.stack([np.eye(4, dtype="<f4"), np.eye(4, dtype="<f4")], axis=0)

    a_pos0 = add_acc(pos0, 5126, "VEC3", True)
    a_pos1 = add_acc(pos1, 5126, "VEC3", True)
    a_nrm = add_acc(nrm, 5126, "VEC3")
    a_jnt = add_acc(jnt, 5121, "VEC4")
    a_wgt = add_acc(wgt, 5126, "VEC4")
    a_idx = add_acc(idx_arr, 5123, "SCALAR")
    a_tb = add_acc(d_blink, 5126, "VEC3", True)
    a_tj = add_acc(d_jaw, 5126, "VEC3", True)
    a_ibm0 = add_acc(ibm, 5126, "MAT4")
    a_ibm1 = add_acc(ibm, 5126, "MAT4")

    # Add 1 NPOT 96x96 PNG (like 768x768 eye texture) and 1 POW2 64x64 PNG
    def png_bytes(w, h, color):
        buf = io.BytesIO()
        Image.new("RGBA", (w, h), color).save(buf, format="PNG")
        return buf.getvalue()

    bv_npot = add_bv(png_bytes(96, 96, (120, 80, 60, 255)))
    bv_pow2 = add_bv(png_bytes(64, 64, (220, 190, 180, 255)))

    while len(bin_buf) % 4:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0, 3, 4]}],
        "nodes": [
            {"name": "Rig", "children": [1]},
            {"name": "pelvis", "children": [2]},
            {"name": "head"},
            {"name": "Body", "mesh": 0, "skin": 0},
            {"name": "Eye", "mesh": 1, "skin": 1},
        ],
        "skins": [
            {"joints": [1, 2], "inverseBindMatrices": a_ibm0, "skeleton": 1},
            {"joints": [1, 2], "inverseBindMatrices": a_ibm1, "skeleton": 1},
        ],
        "materials": [
            {"name": "Cornea and iris"},
            {"name": "Cornea and iris"},
        ],
        "images": [
            {"bufferView": bv_npot, "mimeType": "image/png"},
            {"bufferView": bv_pow2, "mimeType": "image/png"},
        ],
        "meshes": [
            {
                "primitives": [{
                    "attributes": {"POSITION": a_pos0, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
                    "indices": a_idx,
                    "material": 0,
                    "targets": [{"POSITION": a_tb}, {"POSITION": a_tj}],
                }],
                "weights": [0.0, 0.0],
                "extras": {"targetNames": ["eyeBlinkLeft", "jawOpen"]},
            },
            {
                "primitives": [{
                    "attributes": {"POSITION": a_pos1, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt},
                    "indices": a_idx,
                    "material": 1,
                    "targets": [{"POSITION": a_tb}, {"POSITION": a_tj}],
                }],
                "weights": [0.0, 0.0],
                "extras": {"targetNames": ["eyeBlinkLeft", "jawOpen"]},
            },
        ],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    path.write_bytes(pack_glb(gltf, bytes(bin_buf)))


class TestUeGlbSanitizer(unittest.TestCase):
    def test_pow2_resize_and_single_mesh_merge_preserves_arkit_names(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw.glb"
            dst = Path(td) / "ue5_clean.glb"
            _make_synthetic_multi_mesh_glb(src)
            rep = sanitize_ue_glb(src, dst)

            self.assertEqual(rep["meshes_before"], 2)
            self.assertEqual(rep["meshes_after"], 1)
            self.assertEqual(rep["skins_before"], 2)
            self.assertEqual(rep["skins_after"], 1)
            self.assertTrue(rep["all_images_pow2"])
            self.assertEqual(rep["images"][0]["original_wh"], [96, 96])
            self.assertEqual(rep["images"][0]["final_wh"], [128, 128])
            self.assertEqual(rep["images"][1]["final_wh"], [64, 64])
            self.assertEqual(rep["materials"], ["Cornea and iris", "Cornea and iris_02"])
            self.assertTrue(rep["mesh_merge"]["merged"])
            self.assertEqual(rep["mesh_merge"]["primitive_count"], 2)
            self.assertEqual(rep["mesh_merge"]["morph_target_names_preserved"], ["eyeBlinkLeft", "jawOpen"])

            # Verify repacked GLB parses cleanly and image bytes match 128x128 & 64x64
            g, b = parse_glb(dst.read_bytes())
            self.assertEqual(len(g["meshes"]), 1)
            self.assertEqual(len(g["meshes"][0]["primitives"]), 2)
            self.assertEqual(len(g["skins"]), 1)
            bv0 = g["bufferViews"][g["images"][0]["bufferView"]]
            im0 = Image.open(io.BytesIO(b[bv0["byteOffset"] : bv0["byteOffset"] + bv0["byteLength"]]))
            self.assertEqual(im0.size, (128, 128))


if __name__ == "__main__":
    unittest.main()
