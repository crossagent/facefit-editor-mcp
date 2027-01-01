"""Public-safe synthetic candidate; no private faces or production evidence."""
import base64
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path


def artifact(root, name, value):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode("utf8")
    p.write_bytes(raw)
    return {"path": name, "sha256": hashlib.sha256(raw).hexdigest()}


def png(w=92, h=112, style=0):
    """Small RGB/RGBA synthetic visual fixture; not a real photo or production evidence."""
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)

    rgba = style == 3
    data = bytearray()
    for y in range(h):
        data.append(0)
        for x in range(w):
            u = x / w
            v = y / h
            if style == 1:
                c = (244, 145, 99) if 0.3 < u < 0.72 else (99, 177, 226)
            elif style == 2:
                c = (60, 228, 190) if abs(u - 0.5) < 0.03 or abs(v - 0.5) < 0.03 else (15, 22, 30)
            elif style == 3:
                on = abs(u - 0.5) < 0.025 or abs(v - 0.5) < 0.025
                c = (0, 245, 160, 255) if on else (0, 0, 0, 0)
            else:
                c = (100 + int(115 * u), 70 + int(105 * v), 130 + int(90 * (1 - u)))
            data.extend(c)
    color_type = 6 if rgba else 2
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, color_type, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(data)))
        + chunk(b"IEND", b"")
    )


def encoded(values, fmt):
    return base64.b64encode(struct.pack("<" + fmt * len(values), *values)).decode()


def production_fixture(root: Path, version="v1", stage2=True, stage3=True):
    root.mkdir(parents=True, exist_ok=True)
    verts, normals, uvs, indices = [], [], [], []
    nr, nc = 24, 48
    for r in range(nr + 1):
        for c in range(nc + 1):
            phi = math.pi * r / nr
            theta = 2 * math.pi * c / nc
            xx = math.sin(phi) * math.sin(theta)
            yy = math.cos(phi)
            zz = math.sin(phi) * math.cos(theta)
            verts.extend([xx * 0.56, yy * 0.76, zz * 0.53])
            normals.extend([xx, yy, zz])
            uvs.append((c / nc, 1 - r / nr))
    for r in range(nr):
        for c in range(nc):
            a = r * (nc + 1) + c
            b = a + 1
            e = (r + 1) * (nc + 1) + c
            f = e + 1
            indices.extend([a, e, b, b, e, f])
    v_count = len(verts) // 3
    t_count = len(indices) // 3
    uv = [x for i in indices for x in uvs[i]]
    triangle_bytes = struct.pack("<" + "H" * len(indices), *indices)
    frame = {"vertices": encoded(verts, "f"), "normals": encoded(normals, "f")}

    orig_a = artifact(root, "s1-orig-a.png", png(style=0))
    orig_b = artifact(root, "s1-orig-b.png", png(style=0))
    clay_a = artifact(root, "s1-clay-a.png", png(style=1))
    clay_b = artifact(root, "s1-clay-b.png", png(style=1))
    canny_a = artifact(root, "s1-canny-a.png", png(style=3))
    canny_b = artifact(root, "s1-canny-b.png", png(style=3))

    geo_doc = {
        "schema": "FaceFit-geometry-review-v1",
        "version": "g1",
        "backend": "humanoit",
        "mesh_viewer": {
            "vertex_count": v_count,
            "triangle_count": t_count,
            "triangles": base64.b64encode(triangle_bytes).decode(),
            "frames": {"neutral": frame, "a": frame, "b": frame},
        },
        "views": [
            {"id": "a", "kind": "photo", "yaw": 0.0, "pitch": 5.0, "original": orig_a, "clay_render": clay_a, "clay_canny": canny_a},
            {"id": "b", "kind": "video", "yaw": -28.5, "pitch": 12.0, "original": orig_b, "clay_render": clay_b, "clay_canny": canny_b},
        ],
    }
    geo = artifact(root, "geometry.json", geo_doc)
    tex = artifact(root, f"texture-{version}.png", png(128, 128, 1 if version == "v1" else 0))
    uvref = artifact(root, "uv.json", {"schema": "FaceFit-uv-corners-v1", "triangles_sha256": hashlib.sha256(triangle_bytes).hexdigest(), "uv_f32le": encoded(uv, "f")})
    mask = artifact(root, "shape-mask.png", png(style=2))
    contour = artifact(root, "shape-contours.json", {"fixture": "synthetic shape-only data"})
    edge = artifact(root, "edge-shapes.json", {"schema": "FaceFit-material-boundaries-v1", "mask_layers": [mask], "contour_source": contour})
    video = artifact(root, "synthetic-video.dat", b"not a real video: transport test fixture")
    blend = artifact(root, "synthetic-production-asset.dat", b"not a real blend: transport test fixture")
    light = artifact(root, "light.json", {"schema": "FaceFit-preview-lights-v1", "coordinate_space": "native_display", "ambient": 0.24, "lights": [{"type": "directional", "vector": [-1, 0.4, 0.9], "energy": 0.8}]})
    image = artifact(root, "source-frame.png", png())
    canny = artifact(root, "edge-overlay.png", png(style=2))
    render = artifact(root, "unlit-preview.png", png(style=1))
    views = [{"id": i, "time_sec": t, "roi": [0.2, 0.25, 0.6, 0.6], "original": image, "canny_comparison": canny, "blender_render": render, "candidate_edge_overlay": canny} for i, t in [("a", 1.0), ("b", 2.0)]]
    common = {"schema": "FaceFit-stage-candidate-v1", "version": version, "geometry_review_sha256": geo["sha256"], "source_video": video, "production_asset": blend, "base_color": tex, "uv": uvref, "edge_shapes": edge, "views": views}
    m = {"schema": "FaceFit-production-v1", "run_id": "synthetic", "version": version, "geometry_review": geo}
    if stage2:
        m["stage2"] = artifact(root, f"stage2-{version}.json", {**common, "stage": 2, "render_mode": "unlit_base_color", "canny_mode": "unlit_material_vs_video"})
    if stage3:
        m["stage3"] = artifact(root, f"stage3-{version}.json", {**common, "stage": 3, "lighting": light, "lighting_solution": light})
    return artifact(root, f"manifest-{version}.json", m)["path"]


if __name__ == "__main__":
    import argparse
    from facefit_editor.editor_server import Editor
    from facefit_editor.production import ProductionReview

    p = argparse.ArgumentParser()
    p.add_argument("workspace", type=Path)
    a = p.parse_args()
    manifest = production_fixture(a.workspace)
    editor = Editor(a.workspace)
    prod = ProductionReview(editor)
    prod.open(manifest)
    editor.write_new("synthetic-fourstage.html", prod.html())
    print(a.workspace / "synthetic-fourstage.html")
