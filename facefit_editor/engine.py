"""Official GNM dependency adapter. Only observations, parameter arrays, and native geometry are persisted."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import camera, collection, correspondences, first_order_fitter, forward, parameters
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.metrics import pixel_reprojection
from gnm.prediction.fitter.processors import box, gmr, image_io, intrinsics, landmark_weights, landmarks, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.predictors import gmr as regressor, landmarks as glr
from gnm.prediction.predictors.detectors import sliding_window_detector
from gnm.shape import gnm_jax, gnm_numpy

S = scenario.Scenario.SINGLE_PERSON_IMAGES


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(p: Path, v) -> None:
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False), "utf8")


def model_info(model_dir: Path):
    model_files = [
        model_dir / "gnm_head.npz",
        model_dir / "glr/metadata.json",
        model_dir / "glr/model.tflite",
        model_dir / "metadata.json",
        model_dir / "model.tflite",
    ]
    if not all(p.exists() for p in model_files):
        raise ValueError("official V4 model assets missing; run fetch-models or supply --models")
    m = gnm_numpy.GNM.from_custom_file(model_files[0])
    gnm_loader.register_fitter_vertex_groups(m)
    meta = json.loads(model_files[1].read_text(encoding="utf-8"))
    sig = next(s for s in meta["signatures"] if s["signature_name"] == meta["default_signature"])
    idx = np.asarray(next(t for t in sig["tasks"] if t["name"] == "landmarks")["landmarks"]["landmark_indices"])
    if len(idx) != 729 or len(set(idx)) != 729 or m.num_vertices != 17821:
        raise ValueError("expected GNM Head V4 and 729 GLR indices")
    fp = {"glr_metadata_sha256": sha(model_files[1]), "gnm_head_sha256": sha(model_files[0])}
    return m, idx, fp, {p.relative_to(model_dir).as_posix(): sha(p) for p in model_files}


def extract(p):
    z = {k: np.asarray(getattr(p.gnm, k).value) for k in ["identity", "expression", "rotations", "translation"]}
    z.update({k: np.asarray(getattr(p.camera, k).value) for k in ["focal_length", "principal_point", "position", "rotation", "image_size"]})
    z["K"] = np.asarray(p.camera.intrinsic_matrix)
    z["w2c"] = np.asarray(p.camera.world_to_camera_matrix)
    return z


def prepare(run: Path, manifest: Path, model_dir: Path):
    run.mkdir(parents=True, exist_ok=False)
    (run / "fit").mkdir()
    (run / "images").mkdir()
    m, idx, fp, digests = model_info(model_dir)
    dump(run / "model-fingerprint.json", digests)
    glr_model = glr.LandmarkModel.from_custom_dir(model_dir / "glr")
    gm = regressor.GMRModel.from_custom_dir(model_dir, signature="inference_with_camera_to_image")
    detector = sliding_window_detector.SlidingWindowDetector(model=glr_model, roi_size_ratios=(0.75, 1.0, 1.25), overlap=0.4)
    items = json.loads(manifest.read_text("utf8"))
    if not 2 <= len(items) <= 20:
        raise ValueError("provide 2-20 images of the same person")
    imgs, boxes, rows = [], [], []
    W, H = 720, 960
    for i, item in enumerate(items):
        source = Path(item["file"]).resolve(strict=True)
        suffix = source.suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".webp"):
            raise ValueError("unsupported image format")
        dst = run / "images" / f"photo-{i + 1:02d}{suffix}"
        shutil.copyfile(source, dst)
        image = ImageOps.exif_transpose(Image.open(dst)).convert("RGB")
        w, h = image.size
        scale = min(W / w, H / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        x, y = (W - nw) // 2, (H - nh) // 2
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[y : y + nh, x : x + nw] = np.asarray(image.resize((nw, nh), Image.Resampling.LANCZOS))
        if item.get("box") is not None:
            bb = np.array(item["box"], float) * scale + np.tile([x, y], 2)
        else:
            cand = detector.predict_from_image(canvas)
            if not cand:
                raise ValueError(f"face detection failed for photo-{i + 1:02d}; supply a tight face box")
            bb = np.asarray(cand[0].xyxy, float)
        bb = np.clip(bb, [0, 0, 0, 0], [W, H, W, H])
        if not np.all(np.isfinite(bb)) or np.any(bb[2:] <= bb[:2]):
            raise ValueError("invalid face box")
        rows.append(
            dict(
                id=f"photo-{i + 1:02d}",
                kind="photo",
                file=dst.relative_to(run).as_posix(),
                sha256=sha(dst),
                native_wh=[w, h],
                scale=scale,
                pad_left_top=[x, y],
                xyxy=bb.tolist(),
            )
        )
        imgs.append(canvas)
        boxes.append(bb)
        print("prepared", rows[-1]["id"], flush=True)
    dump(run / "inputs.json", {"size_wh": [W, H], "fit": rows, "excluded": []})
    builder = collection_builder.CollectionBuilder.from_scenario(S, image_processor=image_io.ImageProcessor.from_images(imgs), gnm_np=m)
    procs = (
        builder.processors[0],
        box.ConstantBoxProcessor.create(np.asarray(boxes, dtype="f")[None, :, None, :]),
        landmarks.DenseLandmarksProcessor(model=glr_model),
        *builder.processors[1:],
        landmark_weights.OutOfFrameWeightsProcessor(),
        intrinsics.IntrinsicsFromImageSizeProcessor(),
        gmr.GMRProcessor(model=gm, gnm_np=m),
        pnp_initializer.GNMPnPInitializer(gnm_np=m),
    )
    obs = collection.Collection()
    params = parameters.FittingParameters()
    for proc in procs:
        print("processor", type(proc).__name__, flush=True)
        obs, params = proc.process(obs, params)
    np.savez_compressed(
        run / "fit/landmarks.npz",
        points=np.asarray(obs.landmarks.points),
        weights=np.asarray(obs.landmarks.weights),
        mask=np.asarray(obs.landmarks.mask),
    )
    np.savez_compressed(run / "fit/initial.npz", **extract(params))
    print("PREPARE_OK", flush=True)


def restore_initial(z):
    g = parameters.GNMParameters.create(
        z["identity"], z["expression"], z["rotations"], z["translation"],
        optimize_expression=True, optimize_rotations=True, optimize_translation=True,
    )
    c = camera.Camera.create(
        image_size=z["image_size"], rotation=z["rotation"], position=z["position"],
        focal_length=z["focal_length"], principal_point=z["principal_point"],
        optimize_focal_length=True,
        sharing=S.camera_sharing.extrinsics, intrinsics_sharing=S.camera_sharing.intrinsics,
    )
    return parameters.FittingParameters(gnm=g, camera=c)


def fit(run: Path, model_dir: Path):
    m, idx, fp, digests = model_info(model_dir)
    if json.loads((run / "model-fingerprint.json").read_text(encoding="utf-8")) != digests:
        raise ValueError("model weights changed since prepare")
    manifest_record = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
    rows = manifest_record["fit"]
    for row in rows:
        if sha(run / row["file"]) != row["sha256"]:
            raise ValueError("source image changed")
    with np.load(run / "fit/landmarks.npz", allow_pickle=False) as z:
        q = {k: z[k] for k in z.files}
    target = run / "candidates"
    target.mkdir(exist_ok=True)
    n = len(list(target.glob("candidate-*"))) + 1
    out = target / f"candidate-{n:03d}"
    out.mkdir(exist_ok=False)
    (out / "fit").mkdir()
    np.savez_compressed(out / "fit/landmarks.npz", **q)
    dump(out / "inputs.json", {"size_wh": manifest_record["size_wh"], "fit": [{**row, "file": (Path("../..") / row["file"]).as_posix()} for row in rows], "excluded": []})
    with np.load(run / "fit/initial.npz", allow_pickle=False) as z:
        init = restore_initial(z)
    corr = correspondences.LandmarkCorrespondences.create(idx)
    obs = collection.Collection.from_same_person_images(q["points"][0, :, 0], corr, weights=q["weights"][0, :, 0], landmark_mask=q["mask"][0, :, 0])
    j = gnm_jax.GNM.from_gnm(m)

    def fn(params_, coll_):
        return forward.landmark_fitting_forward(parameters=params_, collection=coll_, gnm_jnp=j)

    stages = presets.same_person_preset()
    started = time.perf_counter()
    fitter = first_order_fitter.FirstOrderFitter(
        name="facefit", stages=stages, forward_fn=fn,
        losses=face_losses.build_face_loss(gnm_np=m),
        metrics=(pixel_reprojection.PixelReprojectionMetric(),),
        verbose=False,
    )
    result = fitter.fit(collection=obs, parameters=init)
    if result.num_steps_executed != stages[0].num_steps:
        raise ValueError("official fit did not complete")
    params = result.parameters
    z = extract(params)
    np.savez_compressed(out / "fit/optimized.npz", **z)
    f = fn(params, obs)
    K = np.asarray(f.camera.intrinsic_matrix)
    w2c = np.asarray(f.camera.world_to_camera_matrix)
    xy = np.asarray(f.landmarks_2d)
    np.savez_compressed(out / "fit/projected.npz", xy=xy, K=K, w2c=w2c)
    ident = z["identity"].reshape(-1)
    v = m.vertex_positions_bind_pose(ident, np.zeros(m.expression_dim, np.float32))
    head = np.load(model_dir / "gnm_head.npz", allow_pickle=False)
    np.savez_compressed(out / "candidate.npz", xyz=v, faces=head["triangles"], tri_uv=head["triangle_uvs"], identity=ident)
    posed = np.asarray(f.vertices)
    ids = [row["id"] for row in rows]
    np.savez_compressed(out / "posed.npz", ids=ids, identity=ident, expression=z["expression"], rotations=z["rotations"], translation=z["translation"], vertices=posed, K=K, w2c=w2c)
    with (out / "neutral.obj").open("x", encoding="ascii") as stream:
        stream.write("# FaceFit native GNM neutral head, units metres; candidate subject to human review\n")
        for a in v:
            stream.write("v %.9f %.9f %.9f\n" % tuple(a))
        for a in head["triangles"]:
            stream.write("f %d %d %d\n" % tuple(a + 1))
    stats = {
        "steps": int(result.num_steps_executed),
        "solver_seconds": round(time.perf_counter() - started, 3),
        "metrics": {k: float(x) for k, x in result.final_metrics.items()},
        "candidate_sha256": sha(out / "candidate.npz"),
        "review_approved": False,
        "vertex_count": len(v),
        "identity_dim": len(ident),
    }
    dump(out / "result.json", stats)
    dump(run / "latest.json", {"candidate": out.name, "result": stats})
    print("FIT_COMPLETE", out.name, stats, flush=True)


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("action", choices=["prepare", "fit"])
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--models", type=Path, required=True)
    c.add_argument("--manifest", type=Path)
    a = c.parse_args()
    if a.action == "prepare":
        prepare(a.run, a.manifest, a.models)
    else:
        fit(a.run, a.models)


if __name__ == "__main__":
    main()
