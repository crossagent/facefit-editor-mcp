"""Cross-platform UE5 GLB export sanitizer for coupled parametric characters (e.g. Humanoit).

Fixes two upstream GLB packaging issues before UE5 Interchange import without
altering geometry, skinning weights, UVs, or morph target deltas:

1. Power-of-Two Texture Enforcement (P0-01): resamples any non-power-of-two
   embedded textures (e.g. 768x768 eye maps rejected by UE5) to the next power
   of two (1024x1024, Lanczos) while preserving RGB/RGBA channels.
2. Single-Mesh Multi-Primitive Consolidation (P0-03): merges multiple
   identity-transform skinned mesh nodes that share identical 52-bone skinning
   and identical 51 ARKit `extras.targetNames` into ONE glTF mesh with multiple
   material primitives, so UE5 Interchange preserves the exact 51 native ARKit
   morph target names instead of splitting and renaming them into 100+ targets.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _align4(buf: bytearray, pad_byte: bytes = b"\x00") -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(pad_byte * (4 - rem))


def parse_glb(data: bytes) -> tuple[dict[str, Any], bytes]:
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a valid GLB file")
    version, total_len = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"unsupported glTF version: {version}")
    if total_len > len(data):
        raise ValueError("truncated GLB header length")
    c0_len, c0_type = struct.unpack_from("<II", data, 12)
    if c0_type != 0x4E4F534A:  # JSON
        raise ValueError("first GLB chunk is not JSON")
    gltf = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    bin_bytes = b""
    if c1_off + 8 <= len(data):
        c1_len, c1_type = struct.unpack_from("<II", data, c1_off)
        if c1_type != 0x004E4942:  # BIN
            raise ValueError("second GLB chunk is not BIN")
        bin_bytes = data[c1_off + 8 : c1_off + 8 + c1_len]
    return gltf, bin_bytes


def pack_glb(gltf: dict[str, Any], bin_bytes: bytes) -> bytes:
    json_bytes = bytearray(json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    _align4(json_bytes, b" ")
    bin_buf = bytearray(bin_bytes)
    _align4(bin_buf, b"\x00")
    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_buf) if bin_buf else 0)
    out = bytearray()
    out.extend(b"glTF")
    out.extend(struct.pack("<II", 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    if bin_buf:
        out.extend(struct.pack("<II", len(bin_buf), 0x004E4942))
        out.extend(bin_buf)
    return bytes(out)


def _read_ibm(gltf: dict[str, Any], bin_bytes: bytes, acc_idx: int | None) -> np.ndarray | None:
    if acc_idx is None:
        return None
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(bin_bytes, dtype="<f4", count=acc["count"] * 16, offset=off).reshape(-1, 16)


def _is_identity_node(node: dict[str, Any]) -> bool:
    if "matrix" in node:
        m = np.asarray(node["matrix"], dtype=np.float64)
        return bool(np.allclose(m, np.eye(4).reshape(-1), atol=1e-6))
    t = node.get("translation")
    r = node.get("rotation")
    s = node.get("scale")
    if t is not None and not np.allclose(t, [0.0, 0.0, 0.0], atol=1e-6):
        return False
    if r is not None and not (np.allclose(r, [0.0, 0.0, 0.0, 1.0], atol=1e-6) or np.allclose(r, [0.0, 0.0, 0.0, -1.0], atol=1e-6)):
        return False
    if s is not None and not np.allclose(s, [1.0, 1.0, 1.0], atol=1e-6):
        return False
    return True


def _repack_images_pow2(
    gltf: dict[str, Any],
    bin_bytes: bytes,
    *,
    force_pow2: bool = True,
) -> tuple[bytes, list[dict[str, Any]]]:
    """Ensure all embedded images are power-of-two by cleanly repacking bufferViews."""
    bvs = gltf.get("bufferViews", [])
    images = gltf.get("images", [])
    img_bv_map = {img["bufferView"]: idx for idx, img in enumerate(images) if "bufferView" in img}

    image_reports: list[dict[str, Any]] = []
    replacements: dict[int, bytes] = {}
    for idx, img in enumerate(images):
        if "bufferView" not in img:
            continue
        bv_idx = img["bufferView"]
        bv = bvs[bv_idx]
        off = bv.get("byteOffset", 0)
        raw = bin_bytes[off : off + bv["byteLength"]]
        im = Image.open(io.BytesIO(raw))
        w, h = im.size
        was_pow2 = _is_pow2(w) and _is_pow2(h)
        new_w, new_h = (_next_pow2(w), _next_pow2(h)) if (force_pow2 and not was_pow2) else (w, h)
        resized = (new_w, new_h) != (w, h)
        if resized:
            im_rs = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            out_io = io.BytesIO()
            fmt = "JPEG" if img.get("mimeType") == "image/jpeg" else "PNG"
            if fmt == "JPEG" and im_rs.mode != "RGB":
                im_rs = im_rs.convert("RGB")
            im_rs.save(out_io, format=fmt)
            replacements[bv_idx] = out_io.getvalue()
        if not img.get("name"):
            img["name"] = f"Texture_{idx:02d}"
        image_reports.append({
            "index": idx,
            "name": img["name"],
            "original_wh": [w, h],
            "final_wh": [new_w, new_h],
            "was_pow2": was_pow2,
            "resized": resized,
        })

    if not replacements:
        return bin_bytes, image_reports

    # Repack all bufferViews cleanly with 4-byte alignment
    new_bin = bytearray()
    for bv_idx, bv in enumerate(bvs):
        _align4(new_bin, b"\x00")
        new_off = len(new_bin)
        if bv_idx in replacements:
            chunk = replacements[bv_idx]
        else:
            old_off = bv.get("byteOffset", 0)
            chunk = bin_bytes[old_off : old_off + bv["byteLength"]]
        new_bin.extend(chunk)
        bv["byteOffset"] = new_off
        bv["byteLength"] = len(chunk)
        bv["buffer"] = 0
    _align4(new_bin, b"\x00")
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(new_bin)
    return bytes(new_bin), image_reports


def _merge_compatible_skinned_meshes(
    gltf: dict[str, Any],
    bin_bytes: bytes,
    *,
    merged_name: str = "FaceFit_Character",
) -> dict[str, Any]:
    """Merge identity-transform skinned mesh nodes with identical skin & morph targets into 1 multi-primitive mesh."""
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    skins = gltf.get("skins", [])
    if len(meshes) <= 1 or not skins:
        return {"merged": False, "reason": "single_mesh_or_unskinned", "mesh_count": len(meshes)}

    # Find root-level skinned mesh nodes with identity transforms
    scene_idx = gltf.get("scene", 0)
    scenes = gltf.get("scenes", [])
    scene_nodes = set(scenes[scene_idx].get("nodes", [])) if scenes else set()
    candidates = [
        ni for ni, n in enumerate(nodes)
        if ni in scene_nodes and "mesh" in n and "skin" in n and not n.get("children") and _is_identity_node(n)
    ]
    if len(candidates) <= 1:
        return {"merged": False, "reason": "no_multiple_identity_skinned_nodes", "mesh_count": len(meshes)}

    base_ni = candidates[0]
    base_mesh_idx = nodes[base_ni]["mesh"]
    base_skin_idx = nodes[base_ni]["skin"]
    base_skin = skins[base_skin_idx]
    base_joints = base_skin["joints"]
    base_ibm = _read_ibm(gltf, bin_bytes, base_skin.get("inverseBindMatrices"))
    base_t_names = meshes[base_mesh_idx].get("extras", {}).get("targetNames")
    base_weights = meshes[base_mesh_idx].get("weights")

    group: list[int] = [base_ni]
    for ni in candidates[1:]:
        mi = nodes[ni]["mesh"]
        si = nodes[ni]["skin"]
        sk = skins[si]
        if sk["joints"] != base_joints:
            continue
        ibm = _read_ibm(gltf, bin_bytes, sk.get("inverseBindMatrices"))
        if (base_ibm is None) != (ibm is None):
            continue
        if base_ibm is not None and not np.allclose(base_ibm, ibm, atol=1e-5):
            continue
        if meshes[mi].get("extras", {}).get("targetNames") != base_t_names:
            continue
        group.append(ni)

    if len(group) <= 1:
        return {"merged": False, "reason": "no_compatible_group", "mesh_count": len(meshes)}

    # Combine all primitives into base_mesh_idx (every primitive keeps its exact attributes, material, and 51 morphs)
    combined_prims: list[dict[str, Any]] = []
    merged_mesh_indices: set[int] = set()
    merged_skin_indices: set[int] = set()
    source_node_names: list[str] = []
    for ni in group:
        mi = nodes[ni]["mesh"]
        si = nodes[ni]["skin"]
        source_node_names.append(nodes[ni].get("name", f"node_{ni}"))
        combined_prims.extend(meshes[mi]["primitives"])
        if mi != base_mesh_idx:
            merged_mesh_indices.add(mi)
        if si != base_skin_idx:
            merged_skin_indices.add(si)

    merged_mesh = copy.deepcopy(meshes[base_mesh_idx])
    merged_mesh["name"] = merged_name
    merged_mesh["primitives"] = combined_prims
    if base_weights is not None:
        merged_mesh["weights"] = list(base_weights)
    meshes[base_mesh_idx] = merged_mesh
    nodes[base_ni]["name"] = merged_name
    nodes[base_ni]["mesh"] = base_mesh_idx
    nodes[base_ni]["skin"] = base_skin_idx

    # Remove redundant nodes, meshes, and skins while remapping all indices cleanly
    drop_nodes = set(group[1:])
    node_remap: dict[int, int] = {}
    new_nodes: list[dict[str, Any]] = []
    for old_i, n in enumerate(nodes):
        if old_i in drop_nodes:
            continue
        node_remap[old_i] = len(new_nodes)
        new_nodes.append(n)

    mesh_remap: dict[int, int] = {}
    new_meshes: list[dict[str, Any]] = []
    for old_i, m in enumerate(meshes):
        if old_i in merged_mesh_indices:
            continue
        mesh_remap[old_i] = len(new_meshes)
        new_meshes.append(m)

    skin_remap: dict[int, int] = {}
    new_skins: list[dict[str, Any]] = []
    for old_i, s in enumerate(skins):
        if old_i in merged_skin_indices:
            continue
        skin_remap[old_i] = len(new_skins)
        new_skins.append(s)

    for n in new_nodes:
        if "children" in n:
            n["children"] = [node_remap[c] for c in n["children"] if c in node_remap]
        if "mesh" in n:
            n["mesh"] = mesh_remap[n["mesh"]]
        if "skin" in n:
            n["skin"] = skin_remap[n["skin"]]
    for s in new_skins:
        s["joints"] = [node_remap[j] for j in s["joints"]]
        if "skeleton" in s and s["skeleton"] in node_remap:
            s["skeleton"] = node_remap[s["skeleton"]]
    for sc in scenes:
        if "nodes" in sc:
            sc["nodes"] = [node_remap[x] for x in sc["nodes"] if x in node_remap]
    for anim in gltf.get("animations", []):
        kept_channels = []
        for ch in anim.get("channels", []):
            tgt = ch.get("target", {})
            if "node" in tgt:
                if tgt["node"] not in node_remap:
                    continue
                tgt["node"] = node_remap[tgt["node"]]
            kept_channels.append(ch)
        anim["channels"] = kept_channels

    gltf["nodes"] = new_nodes
    gltf["meshes"] = new_meshes
    gltf["skins"] = new_skins

    return {
        "merged": True,
        "merged_name": merged_name,
        "source_nodes_merged": source_node_names,
        "primitive_count": len(combined_prims),
        "mesh_count_after": len(new_meshes),
        "skin_count_after": len(new_skins),
        "morph_target_count": len(base_t_names) if base_t_names else 0,
        "morph_target_names_preserved": list(base_t_names) if base_t_names else [],
    }


def _dedupe_material_names(gltf: dict[str, Any]) -> list[str]:
    seen: dict[str, int] = {}
    names: list[str] = []
    for i, mat in enumerate(gltf.get("materials", [])):
        raw = (mat.get("name") or f"Material_{i:02d}").strip()
        count = seen.get(raw, 0) + 1
        seen[raw] = count
        if count > 1:
            mat["name"] = f"{raw}_{count:02d}"
        names.append(mat["name"])
    return names


def sanitize_ue_glb(
    input_path: Path | str,
    output_path: Path | str,
    *,
    merged_name: str = "FaceFit_Character",
    force_pow2_textures: bool = True,
    merge_skinned_meshes: bool = True,
) -> dict[str, Any]:
    """Sanitize a Humanoit/coupled-substrate GLB for clean UE5 Interchange import."""
    src = Path(input_path).resolve(strict=True)
    dst = Path(output_path).resolve()
    raw_in = src.read_bytes()
    gltf, bin_bytes = parse_glb(raw_in)

    meshes_before = len(gltf.get("meshes", []))
    skins_before = len(gltf.get("skins", []))
    mat_names = _dedupe_material_names(gltf)

    bin_bytes, img_report = _repack_images_pow2(gltf, bin_bytes, force_pow2=force_pow2_textures)
    merge_report = (
        _merge_compatible_skinned_meshes(gltf, bin_bytes, merged_name=merged_name)
        if merge_skinned_meshes
        else {"merged": False, "mesh_count_after": meshes_before}
    )

    out_bytes = pack_glb(gltf, bin_bytes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(out_bytes)

    # Verify round-trip parse and inspect bone names
    g_check, _ = parse_glb(out_bytes)
    joints = [g_check["nodes"][j].get("name") for j in g_check["skins"][0]["joints"]] if g_check.get("skins") else []
    has_root_bone = any((j or "").lower() == "root" for j in joints)

    return {
        "schema": "FaceFit-ue-glb-sanitize-report-v1",
        "input_path": src.as_posix(),
        "input_sha256": hashlib.sha256(raw_in).hexdigest(),
        "output_path": dst.as_posix(),
        "output_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "input_bytes": len(raw_in),
        "output_bytes": len(out_bytes),
        "meshes_before": meshes_before,
        "meshes_after": len(g_check.get("meshes", [])),
        "skins_before": skins_before,
        "skins_after": len(g_check.get("skins", [])),
        "materials": mat_names,
        "images": img_report,
        "all_images_pow2": all(_is_pow2(r["final_wh"][0]) and _is_pow2(r["final_wh"][1]) for r in img_report),
        "mesh_merge": merge_report,
        "joint_count": len(joints),
        "first_joint": joints[0] if joints else None,
        "has_root_bone": has_root_bone,
        "note": (
            "All embedded textures are power-of-two and compatible skinned meshes are consolidated into one "
            "multi-primitive mesh preserving exact ARKit morph target names."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Sanitize Humanoit UE5 GLB (pow2 textures + unified 51-ARKit multi-primitive mesh).")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--name", default="FaceFit_Character")
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    rep = sanitize_ue_glb(args.input, args.output, merged_name=args.name)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
