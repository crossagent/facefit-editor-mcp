"""Deterministic GNM -> Humanoit pose, translation, and expression bridge.

Transfers Google GNM per-frame outputs (383-dim expression, 4-joint rotations
[neck, head, left_eye, right_eye], global translation, pinhole K/w2c) into
Humanoit controls and calibrated camera extrinsics with two complementary pose
modes:

1. ``camera_exact``: keeps the Humanoit body in its neutral Stage-1 bind while
   driving live facial expressions (``activation.*``) and folding the exact
   6-DoF GNM rigid head transform into the ``humanoit_review_capture`` camera
   extrinsics. Zero neck-skinning drift; ideal for Stage 1/2/3 pixel-aligned
   review overlays.
2. ``rig_pose``: decomposes the GNM neck/head orientation into exact local ZYX
   Euler degrees for Humanoit's ``neck_01`` and ``head`` joints (plus optional
   ``rootOffsetMm`` translation) via ``humanoit_set_pose``, matching the UE5
   mannequin skeleton for Stage 3 world-space relighting and UE5 animation.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Humanoit's official 51 ARKit blendshape order (matches GLB targetNames & UE5).
ARKIT_51_NAMES: tuple[str, ...] = (
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft",
    "eyeLookUpLeft", "eyeSquintLeft", "eyeWideLeft", "eyeBlinkRight",
    "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight", "jawForward", "jawLeft",
    "jawRight", "jawOpen", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthRollLower", "mouthRollUpper",
    "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

EYE_LOOK_INDICES: tuple[int, ...] = (1, 2, 3, 4, 8, 9, 10, 11)
SOLVE_SKIN_INDICES: tuple[int, ...] = tuple(i for i in range(50) if i not in EYE_LOOK_INDICES)

# Default clean ARKit-51 -> Humanoit MetaHuman raw activation.* mapping
# (derived from Humanoit CharacterRuntime/model.json portrait.expressions,
# stripping the 0.031 stray browLateralL calibration artifact on unrelated shapes).
DEFAULT_ARKIT_TO_ACTIVATION: dict[str, dict[str, float]] = {
    "eyeBlinkLeft": {"eyeBlinkL": 1.0},
    "eyeLookDownLeft": {"eyeLookDownL": 1.0},
    "eyeLookInLeft": {"eyeLookRightL": 1.0},
    "eyeLookOutLeft": {"eyeLookLeftL": 1.0},
    "eyeLookUpLeft": {"eyeLookUpL": 1.0},
    "eyeSquintLeft": {"eyeSquintInnerL": 1.0},
    "eyeWideLeft": {"eyeWidenL": 1.0},
    "eyeBlinkRight": {"eyeBlinkR": 1.0},
    "eyeLookDownRight": {"eyeLookDownR": 1.0},
    "eyeLookInRight": {"eyeLookLeftR": 1.0},
    "eyeLookOutRight": {"eyeLookRightR": 1.0},
    "eyeLookUpRight": {"eyeLookUpR": 1.0},
    "eyeSquintRight": {"eyeSquintInnerR": 1.0},
    "eyeWideRight": {"eyeWidenR": 1.0},
    "jawForward": {"jawFwd": 0.999},
    "jawLeft": {"jawLeft": 1.0},
    "jawRight": {"jawRight": 1.0},
    "jawOpen": {"jawOpen": 1.0},
    "mouthFunnel": {"mouthFunnelUL": 1.0, "mouthFunnelUR": 1.0, "mouthFunnelDL": 1.0, "mouthFunnelDR": 1.0},
    "mouthPucker": {
        "mouthLipsPurseUL": 1.0, "mouthLipsPurseUR": 1.0, "mouthLipsPurseDL": 1.0, "mouthLipsPurseDR": 1.0,
        "mouthFunnelUL": 0.752, "mouthFunnelUR": 0.752, "mouthFunnelDL": 0.752, "mouthFunnelDR": 0.752,
        "mouthLipsTowardsUL": 0.412, "mouthLipsTowardsUR": 0.412, "mouthLipsTowardsDL": 0.412, "mouthLipsTowardsDR": 0.412,
    },
    "mouthLeft": {"mouthLeft": 1.0},
    "mouthRight": {"mouthRight": 1.0},
    "mouthSmileLeft": {"mouthCornerPullL": 1.0},
    "mouthSmileRight": {"mouthCornerPullR": 1.0},
    "mouthFrownLeft": {"mouthCornerDepressL": 1.0},
    "mouthFrownRight": {"mouthCornerDepressR": 1.0},
    "mouthDimpleLeft": {"mouthDimpleL": 1.0},
    "mouthDimpleRight": {"mouthDimpleR": 1.0},
    "mouthStretchLeft": {"mouthStretchL": 1.0},
    "mouthStretchRight": {"mouthStretchR": 1.0},
    "mouthRollLower": {
        "mouthLowerLipRollInL": 1.0, "mouthLowerLipRollInR": 1.0,
        "mouthUpperLipRollInL": 0.499, "mouthUpperLipRollInR": 0.499,
    },
    "mouthRollUpper": {"mouthUpperLipRollInL": 0.998, "mouthUpperLipRollInR": 0.998},
    "mouthShrugLower": {"jawChinRaiseDL": 1.0, "jawChinRaiseDR": 1.0},
    "mouthShrugUpper": {"jawChinRaiseUL": 1.0, "jawChinRaiseUR": 1.0},
    "mouthPressLeft": {"mouthPressUL": 1.0, "mouthPressDL": 1.0},
    "mouthPressRight": {"mouthPressUR": 1.0, "mouthPressDR": 1.0},
    "mouthLowerDownLeft": {"mouthLowerLipDepressL": 1.0},
    "mouthLowerDownRight": {"mouthLowerLipDepressR": 1.0},
    "mouthUpperUpLeft": {"mouthUpperLipRaiseL": 1.0},
    "mouthUpperUpRight": {"mouthUpperLipRaiseR": 1.0},
    "browDownLeft": {"browDownL": 1.0},
    "browDownRight": {"browDownR": 1.0},
    "browInnerUp": {"browRaiseInL": 1.0, "browRaiseInR": 1.0, "browLateralL": 1.0, "browLateralR": 1.0},
    "browOuterUpLeft": {"browRaiseOuterL": 1.0, "browRaiseInL": 1.0},
    "browOuterUpRight": {"browRaiseOuterR": 1.0, "browRaiseInR": 1.0},
    "cheekPuff": {"mouthCheekBlowL": 1.0, "mouthCheekBlowR": 1.0, "mouthLipsBlowL": 1.0, "mouthLipsBlowR": 1.0},
    "cheekSquintLeft": {"eyeCheekRaiseL": 1.0},
    "cheekSquintRight": {"eyeCheekRaiseR": 1.0},
    "noseSneerLeft": {"noseWrinkleL": 1.0},
    "noseSneerRight": {"noseWrinkleR": 1.0},
    "tongueOut": {"tongueOut": 0.769, "tongueDown": 0.826, "tongueWide": 0.628, "tongueRight": 0.07},
}

_GLTF_CTYPE = {
    5120: np.int8, 5121: np.uint8, 5122: np.int16,
    5123: np.uint16, 5125: np.uint32, 5126: np.float32,
}
_GLTF_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_arkit_to_activation_table(
    model_json_path: str | Path | None = None,
    *,
    min_coeff: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Load Humanoit's official ARKit-51 -> activation.* mapping from model.json.

    Drops tiny cross-channel calibration artifacts (< ``min_coeff``) such as the
    0.031 ``browLateralL`` offset that would otherwise accumulate across shapes.
    Falls back to :data:`DEFAULT_ARKIT_TO_ACTIVATION` if ``model_json_path`` is
    omitted or unreadable.
    """
    if not model_json_path:
        return {k: dict(v) for k, v in DEFAULT_ARKIT_TO_ACTIVATION.items()}
    path = Path(model_json_path)
    if not path.is_file():
        return {k: dict(v) for k, v in DEFAULT_ARKIT_TO_ACTIVATION.items()}
    data = json.loads(path.read_text(encoding="utf-8"))
    portrait = data.get("portrait", data)
    raw_controls = portrait.get("rawControls")
    expressions = portrait.get("expressions")
    if not raw_controls or not expressions:
        return {k: dict(v) for k, v in DEFAULT_ARKIT_TO_ACTIVATION.items()}
    out: dict[str, dict[str, float]] = {}
    for name, rows in expressions.items():
        channels: dict[str, float] = {}
        for idx, amt in rows:
            val = float(amt) / 100000.0
            if val >= min_coeff:
                channels[str(raw_controls[int(idx)])] = round(val, 6)
        if not channels and rows:
            idx, amt = max(rows, key=lambda r: r[1])
            channels[str(raw_controls[int(idx)])] = round(float(amt) / 100000.0, 6)
        out[str(name)] = channels
    return out


def read_humanoit_glb(glb_path: str | Path) -> dict[str, Any]:
    """Read neutral body mesh, 51 sparse ARKit morph targets, and bone world bind frames."""
    data = Path(glb_path).read_bytes()
    magic, _ver, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67:
        raise ValueError(f"Not a valid binary glTF (.glb): {glb_path}")
    c0_len, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    c1_len, _ = struct.unpack_from("<II", data, c1_off)
    bin_buf = data[c1_off + 8 : c1_off + 8 + c1_len]

    def read_acc(idx: int) -> np.ndarray:
        acc = gltf["accessors"][idx]
        ncomp = _GLTF_NCOMP[acc["type"]]
        count = int(acc["count"])
        dtype = _GLTF_CTYPE[acc["componentType"]]
        if "bufferView" in acc:
            bv = gltf["bufferViews"][acc["bufferView"]]
            off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            arr = np.frombuffer(bin_buf, dtype=dtype, count=count * ncomp, offset=off).copy()
            arr = arr.reshape(count, ncomp) if ncomp > 1 else arr
        else:
            arr = np.zeros((count, ncomp) if ncomp > 1 else (count,), dtype=dtype)
        if "sparse" in acc:
            sp = acc["sparse"]
            scnt = int(sp["count"])
            ibv = gltf["bufferViews"][sp["indices"]["bufferView"]]
            ioff = int(ibv.get("byteOffset", 0)) + int(sp["indices"].get("byteOffset", 0))
            idxs = np.frombuffer(bin_buf, dtype=_GLTF_CTYPE[sp["indices"]["componentType"]], count=scnt, offset=ioff)
            vbv = gltf["bufferViews"][sp["values"]["bufferView"]]
            voff = int(vbv.get("byteOffset", 0)) + int(sp["values"].get("byteOffset", 0))
            vals = np.frombuffer(bin_buf, dtype=dtype, count=scnt * ncomp, offset=voff)
            if ncomp > 1:
                vals = vals.reshape(scnt, ncomp)
            arr[idxs] = vals
        return arr

    mesh0 = gltf["meshes"][0]
    prim0 = mesh0["primitives"][0]
    positions = read_acc(prim0["attributes"]["POSITION"]).astype(np.float64)
    target_names = list(mesh0.get("extras", {}).get("targetNames", []))
    morph_deltas = np.stack(
        [read_acc(t["POSITION"]).astype(np.float64) for t in prim0.get("targets", [])],
        axis=0,
    )

    nodes = gltf.get("nodes", [])
    parent_map: dict[int, int] = {}
    for idx, node in enumerate(nodes):
        for ch in node.get("children", []):
            parent_map[int(ch)] = idx

    def node_local(idx: int) -> np.ndarray:
        node = nodes[idx]
        M = np.eye(4, dtype=np.float64)
        if "rotation" in node:
            M[:3, :3] = Rotation.from_quat(node["rotation"]).as_matrix()
        if "translation" in node:
            M[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
        return M

    def node_world(idx: int) -> np.ndarray:
        chain: list[int] = []
        cur: int | None = idx
        while cur is not None:
            chain.append(cur)
            cur = parent_map.get(cur)
        M = np.eye(4, dtype=np.float64)
        for c in reversed(chain):
            M = M @ node_local(c)
        return M

    bones: dict[str, np.ndarray] = {}
    for idx, node in enumerate(nodes):
        name = node.get("name")
        if name and node.get("mesh") is None:
            bones[str(name)] = node_world(idx)

    return {
        "positions": positions,
        "target_names": target_names,
        "morph_deltas": morph_deltas,
        "bones": bones,
    }


def kabsch_se3(src: np.ndarray, dst: np.ndarray, *, allow_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute optimal transform dst ~= s * (src @ R.T) + t."""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    A = src - c_src
    B = dst - c_dst
    U, _S, Vt = np.linalg.svd(A.T @ B)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    s = float(np.sum(B * (A @ R.T)) / np.sum(A * A)) if allow_scale else 1.0
    t = c_dst - s * (R @ c_src)
    return s, R, t


def se3_matrix(R: np.ndarray, t: np.ndarray, scale: float = 1.0) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = float(scale) * np.asarray(R, dtype=np.float64)
    M[:3, 3] = np.asarray(t, dtype=np.float64)
    return M


def world_delta_to_bone_euler_zyx_deg(
    R_world_delta: np.ndarray,
    R_bind_world: np.ndarray,
) -> tuple[float, float, float]:
    """Convert a world-space rotation delta into Humanoit local joint Euler [x, y, z] degrees.

    Humanoit applies ``r.multiply(Quaternion.setFromEuler(Euler(x, y, z, 'ZYX')))``
    where ``r`` is the joint's bind orientation in world space, so:
        ``R_world_posed = R_world_delta @ R_bind_world = R_bind_world @ R_local``
        => ``R_local = R_bind_world.T @ R_world_delta @ R_bind_world``.
    """
    R_local = R_bind_world.T @ R_world_delta @ R_bind_world
    z_deg, y_deg, x_deg = Rotation.from_matrix(R_local).as_euler("ZYX", degrees=True)
    return (float(x_deg), float(y_deg), float(z_deg))


def arkit_weights_to_activations(
    arkit_weights: Mapping[str, float],
    mapping: Mapping[str, Mapping[str, float]] = DEFAULT_ARKIT_TO_ACTIVATION,
    *,
    threshold: float = 0.005,
    combine: str = "sum_clamp",
) -> dict[str, float]:
    """Map 51 ARKit blendshape weights [0, 1] into Humanoit ``activation.*`` controls."""
    accum: dict[str, float] = {}
    for arkit_name, weight in arkit_weights.items():
        w = float(np.clip(weight, 0.0, 1.0))
        if w < threshold:
            continue
        channels = mapping.get(arkit_name)
        if not channels:
            continue
        for raw_name, coeff in channels.items():
            val = w * float(coeff)
            if val < threshold:
                continue
            key = f"activation.{raw_name}"
            prev = accum.get(key, 0.0)
            if combine == "max":
                accum[key] = max(prev, min(1.0, val))
            else:
                accum[key] = min(1.0, prev + val)
    return {k: round(float(v), 4) for k, v in sorted(accum.items()) if v >= threshold}


def build_control_batch(
    next_activations: Mapping[str, float],
    previous_activations: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Build an atomic ``humanoit_set_controls`` batch that zeroes stale activations."""
    keys = set(next_activations.keys())
    if previous_activations:
        keys.update(previous_activations.keys())
    changes: list[dict[str, Any]] = []
    for key in sorted(keys):
        val = round(float(np.clip(next_activations.get(key, 0.0), 0.0, 1.0)), 4)
        changes.append({"id": key, "value": val})
    return changes


def gnm_eye_rotations_to_arkit_gaze(
    rot_eye_left_rad: Sequence[float],
    rot_eye_right_rad: Sequence[float],
    *,
    yaw_range_deg: float = 40.0,
    down_range_deg: float = 40.0,
    up_range_deg: float = 30.0,
) -> dict[str, float]:
    """Convert GNM per-eye axis-angle/Euler rotations (rad) into ARKit eyeLook* weights.

    GNM head coordinate frame: +X = subject's anatomical left, +Y = up, +Z = forward.
    Verified on GNM iris displacements:
      +rot_x -> iris moves -Y (look down)   -> eyeLookDown{Left,Right}
      -rot_x -> iris moves +Y (look up)     -> eyeLookUp{Left,Right}
      +rot_y -> iris moves +X (look left)   -> eyeLookOutLeft / eyeLookInRight
      -rot_y -> iris moves -X (look right)  -> eyeLookInLeft  / eyeLookOutRight
    """
    out = {ARKIT_51_NAMES[i]: 0.0 for i in EYE_LOOK_INDICES}
    for side, rot_rad in (("Left", rot_eye_left_rad), ("Right", rot_eye_right_rad)):
        rx_deg, ry_deg, _rz_deg = np.degrees(np.asarray(rot_rad, dtype=np.float64))
        if rx_deg > 0.0:
            out[f"eyeLookDown{side}"] = float(np.clip(rx_deg / down_range_deg, 0.0, 1.0))
        elif rx_deg < 0.0:
            out[f"eyeLookUp{side}"] = float(np.clip(-rx_deg / up_range_deg, 0.0, 1.0))
        if side == "Left":
            if ry_deg > 0.0:
                out["eyeLookOutLeft"] = float(np.clip(ry_deg / yaw_range_deg, 0.0, 1.0))
            elif ry_deg < 0.0:
                out["eyeLookInLeft"] = float(np.clip(-ry_deg / yaw_range_deg, 0.0, 1.0))
        else:
            if ry_deg > 0.0:
                out["eyeLookInRight"] = float(np.clip(ry_deg / yaw_range_deg, 0.0, 1.0))
            elif ry_deg < 0.0:
                out["eyeLookOutRight"] = float(np.clip(-ry_deg / yaw_range_deg, 0.0, 1.0))
    return out


@dataclass
class FrameTransferResult:
    """Complete deterministic transfer payload for one GNM frame."""

    arkit_weights: dict[str, float]
    activations: dict[str, float]
    camera_exact: dict[str, Any]
    rig_pose: dict[str, Any]
    metrics: dict[str, float]


class GnmHumanoitBridge:
    """Calibrated per-character GNM -> Humanoit transfer bridge."""

    def __init__(
        self,
        *,
        v_gnm_neutral: np.ndarray,
        j_gnm_neutral: np.ndarray,
        expression_basis: np.ndarray,
        vertex_groups: dict[str, np.ndarray],
        scale_gnm_to_hm: float,
        R_gnm_to_hm: np.ndarray,
        t_gnm_to_hm: np.ndarray,
        gnm_expr_idx: np.ndarray,
        hm_expr_idx: np.ndarray,
        vert_weights: np.ndarray,
        basis_hm: np.ndarray,
        arkit_names: list[str],
        bone_world_mats: dict[str, np.ndarray],
        arkit_to_activation: dict[str, dict[str, float]],
        alignment_stats: dict[str, float],
    ) -> None:
        self.v_gnm_neutral = v_gnm_neutral
        self.j_gnm_neutral = j_gnm_neutral
        self.expression_basis = expression_basis
        self.vertex_groups = vertex_groups
        self.scale_gnm_to_hm = float(scale_gnm_to_hm)
        self.R_gnm_to_hm = np.asarray(R_gnm_to_hm, dtype=np.float64)
        self.t_gnm_to_hm = np.asarray(t_gnm_to_hm, dtype=np.float64)
        self.T_gnm_to_hm = se3_matrix(self.R_gnm_to_hm, self.t_gnm_to_hm, self.scale_gnm_to_hm)
        self.T_hm_to_gnm = np.linalg.inv(self.T_gnm_to_hm)
        self.gnm_expr_idx = gnm_expr_idx
        self.hm_expr_idx = hm_expr_idx
        self.vert_weights = vert_weights
        self.basis_hm = basis_hm  # (51, N_expr, 3) in Humanoit world meters
        self.arkit_names = arkit_names
        self.bone_world_mats = bone_world_mats
        self.arkit_to_activation = arkit_to_activation
        self.alignment_stats = alignment_stats
        self._rigid_mask = (vertex_groups["nose_region"] | vertex_groups["forehead_region"]) & vertex_groups["skin_exterior"]
        self._orb_sub = (vertex_groups["left_orbital_region"] | vertex_groups["right_orbital_region"])[gnm_expr_idx]
        self._lip_sub = (
            vertex_groups["upper_lip_region"]
            | vertex_groups["lower_lip_region"]
            | vertex_groups["upper_lip"]
            | vertex_groups["lower_lip"]
        )[gnm_expr_idx]

    @classmethod
    def calibrate(
        cls,
        gnm_head_npz: str | Path,
        gnm_identity: np.ndarray,
        humanoit_glb: str | Path,
        *,
        humanoit_model_json: str | Path | None = None,
        allow_scale: bool = False,
        max_match_mm: float = 2.5,
    ) -> "GnmHumanoitBridge":
        """Calibrate GNM neutral head <-> Stage-1 fitted Humanoit GLB once per character."""
        gm = np.load(gnm_head_npz)
        id_vec = np.asarray(gnm_identity, dtype=np.float64).reshape(-1)
        v_gnm_neutral = gm["template_vertex_positions"].astype(np.float64) + np.tensordot(
            id_vec, gm["vertex_identity_basis"].astype(np.float64), axes=(0, 0)
        )
        j_gnm_neutral = gm["template_joint_positions"].astype(np.float64) + np.tensordot(
            id_vec, gm["joint_identity_basis"].astype(np.float64), axes=(0, 0)
        )
        vg_names = [str(n) for n in gm["vertex_group_names"]]
        vertex_groups = {
            name: (gm["vertex_groups"][i] > 0.5)
            for i, name in enumerate(vg_names)
        }
        expression_basis = gm["expression_basis"].astype(np.float64)

        glb = read_humanoit_glb(humanoit_glb)
        v_hm = glb["positions"]
        arkit_names = glb["target_names"]
        if len(arkit_names) != 51:
            raise ValueError(f"Expected 51 ARKit morph targets in {humanoit_glb}, got {len(arkit_names)}")
        morph_deltas = glb["morph_deltas"]
        bones = glb["bones"]

        neck_y = float(bones["neck_01"][1, 3]) if "neck_01" in bones else float(np.percentile(v_hm[:, 1], 80))
        hm_head_idx = np.where(v_hm[:, 1] > neck_y - 0.02)[0]
        hm_head_pts = v_hm[hm_head_idx]
        tree_hm = cKDTree(hm_head_pts)

        # Robust nose-tip initialization avoids chest/neck local minima.
        skin_ext = vertex_groups["skin_exterior"]
        nose_hm = hm_head_pts[int(np.argmax(hm_head_pts[:, 2]))]
        nose_gnm = v_gnm_neutral[skin_ext][int(np.argmax(v_gnm_neutral[skin_ext][:, 2]))]

        core_mask = (
            vertex_groups["nose_region"]
            | vertex_groups["forehead_region"]
            | vertex_groups["left_orbital_region"]
            | vertex_groups["right_orbital_region"]
            | vertex_groups["left_cheek_region"]
            | vertex_groups["right_cheek_region"]
            | vertex_groups["upper_lip_region"]
            | vertex_groups["lower_lip_region"]
            | vertex_groups["chin_region"]
        ) & skin_ext
        gnm_core = v_gnm_neutral[core_mask]

        R = np.eye(3, dtype=np.float64)
        s = 1.0
        t = nose_hm - nose_gnm
        for it in range(40):
            pts = s * (gnm_core @ R.T) + t
            dists, nn = tree_hm.query(pts)
            thresh = 0.02 if it < 5 else (0.008 if it < 15 else 0.003)
            keep = dists < thresh
            if int(keep.sum()) < 50:
                keep = dists < np.percentile(dists, 50)
            s, R, t = kabsch_se3(gnm_core[keep], hm_head_pts[nn[keep]], allow_scale=allow_scale)

        core_dists, _ = tree_hm.query(s * (gnm_core @ R.T) + t)
        alignment_stats = {
            "scale": float(s),
            "core_median_mm": float(np.median(core_dists) * 1000.0),
            "core_p90_mm": float(np.percentile(core_dists, 90) * 1000.0),
            "core_count": int(len(gnm_core)),
        }

        expr_mask = (
            vertex_groups["left_orbital_region"]
            | vertex_groups["right_orbital_region"]
            | vertex_groups["left_brow_region"]
            | vertex_groups["right_brow_region"]
            | vertex_groups["middle_brow_region"]
            | vertex_groups["upper_lip_region"]
            | vertex_groups["lower_lip_region"]
            | vertex_groups["upper_lip"]
            | vertex_groups["lower_lip"]
            | vertex_groups["nose_region"]
            | vertex_groups["left_cheek_region"]
            | vertex_groups["right_cheek_region"]
            | vertex_groups["left_zygomatic_region"]
            | vertex_groups["right_zygomatic_region"]
            | vertex_groups["left_infraorbital_region"]
            | vertex_groups["right_infraorbital_region"]
            | vertex_groups["chin_region"]
            | vertex_groups["forehead_region"]
        ) & skin_ext
        gnm_expr_all = np.where(expr_mask)[0]
        d_expr, nn_expr = tree_hm.query(s * (v_gnm_neutral[gnm_expr_all] @ R.T) + t)
        valid = d_expr < (max_match_mm / 1000.0)
        gnm_expr_idx = gnm_expr_all[valid]
        hm_expr_idx = hm_head_idx[nn_expr[valid]]

        vert_weights = np.ones(len(gnm_expr_idx), dtype=np.float64)
        is_orb = (vertex_groups["left_orbital_region"] | vertex_groups["right_orbital_region"])[gnm_expr_idx]
        is_lip = (
            vertex_groups["upper_lip_region"]
            | vertex_groups["lower_lip_region"]
            | vertex_groups["upper_lip"]
            | vertex_groups["lower_lip"]
        )[gnm_expr_idx]
        is_brow = (
            vertex_groups["left_brow_region"]
            | vertex_groups["right_brow_region"]
            | vertex_groups["middle_brow_region"]
        )[gnm_expr_idx]
        vert_weights[is_orb] = 3.0
        vert_weights[is_lip] = 3.0
        vert_weights[is_brow] = 2.0

        basis_hm = morph_deltas[:, hm_expr_idx, :]
        arkit_to_act = load_arkit_to_activation_table(humanoit_model_json)

        return cls(
            v_gnm_neutral=v_gnm_neutral,
            j_gnm_neutral=j_gnm_neutral,
            expression_basis=expression_basis,
            vertex_groups=vertex_groups,
            scale_gnm_to_hm=s,
            R_gnm_to_hm=R,
            t_gnm_to_hm=t,
            gnm_expr_idx=gnm_expr_idx,
            hm_expr_idx=hm_expr_idx,
            vert_weights=vert_weights,
            basis_hm=basis_hm,
            arkit_names=arkit_names,
            bone_world_mats=bones,
            arkit_to_activation=arkit_to_act,
            alignment_stats=alignment_stats,
        )

    def expression_vertices(self, gnm_expression: np.ndarray) -> np.ndarray:
        """Evaluate neutral-space expressed GNM vertices from a (383,) coefficient vector."""
        expr = np.asarray(gnm_expression, dtype=np.float64).reshape(-1)
        return self.v_gnm_neutral + np.tensordot(expr, self.expression_basis, axes=(0, 0))

    def extract_gnm_head_se3(
        self,
        *,
        gnm_posed_vertices: np.ndarray,
        gnm_expression_vertices: np.ndarray,
        gnm_joints: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Extract exact 4x4 GNM rigid head transform mapping neutral-space expr verts to posed world."""
        if gnm_joints is not None:
            J_head = np.asarray(gnm_joints[1], dtype=np.float64)
            R_h = J_head[:3, :3]
            t_h = J_head[:3, 3] - R_h @ self.j_gnm_neutral[1]
            T = se3_matrix(R_h, t_h)
        else:
            _, R_h, t_h = kabsch_se3(
                gnm_expression_vertices[self._rigid_mask],
                gnm_posed_vertices[self._rigid_mask],
                allow_scale=False,
            )
            T = se3_matrix(R_h, t_h)
        check = gnm_expression_vertices[self._rigid_mask] @ T[:3, :3].T + T[:3, 3]
        max_err_mm = float(np.linalg.norm(check - gnm_posed_vertices[self._rigid_mask], axis=1).max() * 1000.0)
        return T, max_err_mm

    def solve_expression(
        self,
        *,
        gnm_expression_vertices: np.ndarray,
        rot_eye_left_rad: Sequence[float],
        rot_eye_right_rad: Sequence[float],
        ridge_lambda: float = 5e-5,
    ) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        """Solve 51 ARKit blendshape weights and Humanoit ``activation.*`` controls."""
        gaze_map = gnm_eye_rotations_to_arkit_gaze(rot_eye_left_rad, rot_eye_right_rad)
        w_full = np.zeros(51, dtype=np.float64)
        for idx in EYE_LOOK_INDICES:
            w_full[idx] = gaze_map[self.arkit_names[idx]]

        delta_gnm = self.scale_gnm_to_hm * (
            (gnm_expression_vertices[self.gnm_expr_idx] - self.v_gnm_neutral[self.gnm_expr_idx])
            @ self.R_gnm_to_hm.T
        )
        delta_gaze = np.tensordot(w_full[list(EYE_LOOK_INDICES)], self.basis_hm[list(EYE_LOOK_INDICES)], axes=(0, 0))
        target = delta_gnm - delta_gaze

        sw = np.repeat(self.vert_weights, 3)
        A_mat = self.basis_hm[list(SOLVE_SKIN_INDICES)].reshape(len(SOLVE_SKIN_INDICES), -1).T * sw[:, None]
        b_vec = target.reshape(-1) * sw
        A_aug = np.vstack([A_mat, np.sqrt(ridge_lambda) * np.eye(len(SOLVE_SKIN_INDICES))])
        b_aug = np.concatenate([b_vec, np.zeros(len(SOLVE_SKIN_INDICES))])
        res = lsq_linear(A_aug, b_aug, bounds=(0.0, 1.0), lsmr_tol="auto")
        w_full[list(SOLVE_SKIN_INDICES)] = res.x

        rec = np.tensordot(w_full, self.basis_hm, axes=(0, 0))
        eb = np.linalg.norm(delta_gnm, axis=1) * 1000.0
        ea = np.linalg.norm(delta_gnm - rec, axis=1) * 1000.0
        metrics = {
            "expr_rms_before_mm": float(np.sqrt(np.mean(eb ** 2))),
            "expr_rms_after_mm": float(np.sqrt(np.mean(ea ** 2))),
            "orb_rms_before_mm": float(np.sqrt(np.mean(eb[self._orb_sub] ** 2))),
            "orb_rms_after_mm": float(np.sqrt(np.mean(ea[self._orb_sub] ** 2))),
            "lip_rms_before_mm": float(np.sqrt(np.mean(eb[self._lip_sub] ** 2))),
            "lip_rms_after_mm": float(np.sqrt(np.mean(ea[self._lip_sub] ** 2))),
        }
        arkit_weights = {self.arkit_names[i]: round(float(w_full[i]), 4) for i in range(51)}
        activations = arkit_weights_to_activations(arkit_weights, self.arkit_to_activation)
        return arkit_weights, activations, metrics

    def solve_frame(
        self,
        *,
        gnm_posed_vertices: np.ndarray,
        gnm_rotations: np.ndarray,
        K: np.ndarray,
        w2c: np.ndarray,
        image_width: int,
        image_height: int,
        gnm_expression: np.ndarray | None = None,
        gnm_expression_vertices: np.ndarray | None = None,
        gnm_joints: np.ndarray | None = None,
        neck_share: float = 0.35,
        ridge_lambda: float = 5e-5,
    ) -> FrameTransferResult:
        """Compute complete deterministic expression + camera_exact + rig_pose transfer for one frame."""
        if gnm_expression_vertices is None:
            if gnm_expression is None:
                raise ValueError("Provide either gnm_expression or gnm_expression_vertices")
            gnm_expression_vertices = self.expression_vertices(gnm_expression)

        rot = np.asarray(gnm_rotations, dtype=np.float64)
        arkit_weights, activations, expr_metrics = self.solve_expression(
            gnm_expression_vertices=gnm_expression_vertices,
            rot_eye_left_rad=rot[2],
            rot_eye_right_rad=rot[3],
            ridge_lambda=ridge_lambda,
        )

        T_head_gnm, head_se3_err_mm = self.extract_gnm_head_se3(
            gnm_posed_vertices=gnm_posed_vertices,
            gnm_expression_vertices=gnm_expression_vertices,
            gnm_joints=gnm_joints,
        )
        w2c_gnm = np.asarray(w2c, dtype=np.float64)
        K_mat = np.asarray(K, dtype=np.float64)

        # Mode A (camera_exact): exact 6-DoF rigid head pose folded into camera extrinsics.
        w2c_hm_exact = w2c_gnm @ T_head_gnm @ self.T_hm_to_gnm
        camera_exact = {
            "intrinsics": {
                "fx": float(K_mat[0, 0]),
                "fy": float(K_mat[1, 1]),
                "cx": float(K_mat[0, 2]),
                "cy": float(K_mat[1, 2]),
                "imageWidth": int(image_width),
                "imageHeight": int(image_height),
            },
            "extrinsics": {
                "convention": "opencv",
                "matrix": [float(v) for v in w2c_hm_exact.reshape(-1)],
            },
            "near": 0.05,
            "far": 20.0,
        }

        # Mode B (rig_pose): real neck_01 + head skeletal rotation in Humanoit world space.
        # GNM rot[1] is the head-relative-to-neck axis-angle rotation in GNM head space.
        # Split head-relative-to-body orientation smoothly across neck_01 and head bones.
        R_head_rel_gnm = Rotation.from_rotvec(rot[1]).as_matrix()
        R_head_rel_hm = self.R_gnm_to_hm @ R_head_rel_gnm @ self.R_gnm_to_hm.T
        rotvec_hm = Rotation.from_matrix(R_head_rel_hm).as_rotvec()
        R_neck_delta = Rotation.from_rotvec(neck_share * rotvec_hm).as_matrix()
        R_head_delta = Rotation.from_rotvec((1.0 - neck_share) * rotvec_hm).as_matrix()

        R_bind_neck = self.bone_world_mats["neck_01"][:3, :3]
        R_bind_head = self.bone_world_mats["head"][:3, :3]
        # After neck rotates by R_neck_delta in world space, head's parent-rotated bind is R_neck_delta @ R_bind_head.
        neck_euler_deg = world_delta_to_bone_euler_zyx_deg(R_neck_delta, R_bind_neck)
        head_euler_deg = world_delta_to_bone_euler_zyx_deg(R_head_delta, R_neck_delta @ R_bind_head)

        # Compute exact rigid world transform of the posed Humanoit head under (R_neck_delta, R_head_delta)
        p_neck = self.bone_world_mats["neck_01"][:3, 3]
        p_head = self.bone_world_mats["head"][:3, 3]
        p_head_after_neck = R_neck_delta @ (p_head - p_neck) + p_neck
        T_hm_posed_head = se3_matrix(
            R_head_delta @ R_neck_delta,
            p_head_after_neck - (R_head_delta @ R_neck_delta) @ p_head,
        )
        # Camera that views the skeleton-posed head at the exact same image projection as GNM:
        w2c_hm_rig = w2c_hm_exact @ np.linalg.inv(T_hm_posed_head)

        rig_pose = {
            "stance": "a",
            "rotations": {
                "neck_01": [round(v, 3) for v in neck_euler_deg],
                "head": [round(v, 3) for v in head_euler_deg],
            },
            "rootOffsetMm": [0.0, 0.0, 0.0],
            "camera": {
                "intrinsics": camera_exact["intrinsics"],
                "extrinsics": {
                    "convention": "opencv",
                    "matrix": [float(v) for v in w2c_hm_rig.reshape(-1)],
                },
                "near": 0.05,
                "far": 20.0,
            },
            "gnm_head_euler_deg": [round(float(v), 3) for v in Rotation.from_matrix(R_head_rel_hm).as_euler("xyz", degrees=True)],
        }

        metrics = {
            **expr_metrics,
            "head_se3_err_mm": head_se3_err_mm,
            "active_arkit_count": int(sum(1 for v in arkit_weights.values() if v >= 0.02)),
            "active_activation_count": int(len(activations)),
        }
        return FrameTransferResult(
            arkit_weights=arkit_weights,
            activations=activations,
            camera_exact=camera_exact,
            rig_pose=rig_pose,
            metrics=metrics,
        )
