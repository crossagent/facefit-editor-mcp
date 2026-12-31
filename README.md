# FaceFit Editor MCP

Local, human-in-the-loop four-stage face reconstruction review on top of [Google GNM](https://github.com/google/GNM). This independent editor combines same-person photo fitting, native 3D mesh inspection, synchronized multiview landmark overlays, and iterative refinement. It is **not** a Google product, a new face model, or a redistribution of GNM.

## What it does

- Initial reconstruction: 2–20 images of one consenting subject, automatic GLR face observations and GMR initialization, then Google's original same-person 2,000-step Fitter.
- Review: a rotatable native gray head with 17,821 vertices and 35,324 triangles; 729 corresponding landmarks, with compact (41), professional (351), full (729) and custom display-only templates.
- Advanced corrections: move a 3D target marker in millimetres, preview the predicted projection on all photos using cached pose/skinning/camera calculations. No inference is rerun when rotating, selecting or previewing.
- Re-solve: derive 2D constraints from the explicitly confirmed 3D targets and call the **official Fitter** with only identity beta trainable. Expression, head rotation, translation, focal length, principal point, camera pose and image size stay frozen. Original GLR observations are preserved and photos are always read-only.
- Each solve creates an immutable candidate with native neutral OBJ (metres), 253 identity coefficients, per-photo pose/expressions, projections, and metrics. The next version can be opened alongside the previous one; review always remains human.

This is a research/engineering tool for reproducible likeness work, **not a guarantee of a physically accurate 1:1 head**. Without calibrated acquisition or an independent 3D scan, relative geometry and photo fit cannot prove absolute physical scale. Use diverse angles, neutral expressions, consistent lenses and independent held-out observations. A fitting error is not a likeness certificate. Hair, materials, makeup, lighting and facial detail are separate from geometry; the later-stage App displays real supplied artifacts, not generated assets.

## Production methodology / 四阶段制作审核

The four-stage MCP App preserves the existing native geometry editor and
accepts real, versioned Agent-produced Blender and video artifacts for later
phases:

1. **Geometry / 灰模** — native gray mesh, 41/351/729 landmarks, original recognition,
   model reprojection and alignment deviation; preserve existing GNM refit workflow.
2. **Texture edges / 贴图边缘** — rotate the actual UV-textured model in unlit Base
   Color; per-angle original with ROI, unlit-material vs video Canny comparison,
   and actual Blender unlit render. No numeric score in the human panel. Freeze
   UV and makeup boundary shapes/positions after approval, **not RGB**. Never
   bake light-driven highlights or shadows into color.
3. **Lighting / 光照** — rotate the same textured mesh with current preview lights,
   inspect suggested frames/regions from a continuous stable-lighting video.
   No compulsory nose-tip points, shadow tracks, or yet-undecided validation UI.
4. **Final adjustment / 最终调整** — reserved navigation entry, not implemented.

This review App does not implement automatic video frame selection, texture painting,
or inverse-light solving: a production Agent supplies actual artifacts and
a human/designated verifier declares acceptance. Browser preview is not Blender
Cycles. [Chinese workflow](docs/production-workflow.zh-CN.md) ·
[Artifact and MCP API contract](docs/production-artifacts.md).

## Architecture

```
Consented local photos
    ↓ Google GLR + GMR (once)
Immutable observations and initialization
    ↓ Google Fitter — initial full solve
Native candidate: β, per-photo expression, pose, camera
    ↓ FaceFit Editor
Gray mesh and stored multiview reprojections
    ↓ advanced 3D target intent (optional)
Cached native skinning + camera → derived 2D constraints
    ↓ Google Fitter — β only, other variables frozen
New immutable native candidate → review again
```

Editor and MCP are local; the engine runs in a separate Python process. No photos, faces or fitted identity parameters are sent to a hosted inference service. Only the optional dependency download uses the network. Model files remain outside the repository.

## Install

Python 3.12 or 3.13, Git, a WebGL browser, and sufficient memory/disk for GNM. Tested on Windows Home CPU. Other platforms are not yet independently verified.

```sh
git clone https://github.com/crossagent/facefit-editor-mcp.git
cd facefit-editor-mcp
python -m venv .venv
# Activate your virtual environment, then:
python -m pip install -e ".[engine]"
facefit-fetch-models --models /path/to/local/gnm-models
```

The engine extra installs Google GNM from its official pinned Git commit. Model downloads are from Google's official Hugging Face repositories with SHA-256 checks. The download is approximately 2 GB. No weights or GNM source are vendored. If the models are already installed, point to the existing directory containing gnm_head.npz, GMR model.tflite/metadata.json, and glr/model.tflite/metadata.json.

It is also possible to run the lightweight MCP-only package with a separately installed engine Python and its official dependency checkout:

```sh
python -m pip install -e .
facefit-editor --workspace /path/to/private/workspace --models /path/to/local/gnm-models --engine-python /path/to/engine/python --gnm-source /path/to/official/GNM
```

The workspace must already exist. Only workspace-relative input and output paths are accepted by MCP. The engine models directory is fixed by startup configuration.

## Configure an MCP client (stdio)

```json
{
  "mcpServers": {
    "facefit": {
      "command": "/path/to/venv/bin/facefit-editor",
      "args": ["--workspace", "/path/to/private/workspace", "--models", "/path/to/local/gnm-models"]
    }
  }
}
```

On Windows use the virtual environment's Scripts/facefit-editor.exe. Codex and other MCP hosts that support MCP App resources can display the editor. All hosts can export and open the self-contained HTML via review_export_html in a local browser; offline HTML previews do not require a server or model.

## MCP workflow

1. facefit_prepare(run_id, images, boxes) caches original GLR observations, GMR initial parameters and source fingerprints. Optional boxes are original-image rectangle coordinates. Poll facefit_job_status.
2. facefit_fit(run_id) runs the initial official fit. Poll until completed.
3. facefit_open_candidate(run_id, version) opens the actual solver result. Review the batch in the interactive MCP resource or export the HTML. No model call is required.
4. In advanced mode, move selected 3D target markers; preview projected locations on every photo. Save the target record through MCP or export it as JSON. A proposal does not mean a human approved the candidate.
5. facefit_refit(run_id, targets_file, previous_version, confirmed=true) runs a bounded 300-step **identity-only** official Fitter refinement, using only derived 2D observations and preserving all original GLR observations. The user must confirm before this actual solve. Poll and open the new candidate version.
6. facefit_list_candidates and facefit_export_paths make real candidate records and neutral geometry accessible. Export candidate until human likeness review passes. Do not claim a metric alone proves likeness.

The four-stage review uses `production_open`, `production_current`, `production_status`, `production_record_review`, and `production_export_html` in addition to the original geometry tools. New Agent candidates require immutable new manifests. See the artifact protocol for the local UV bridge and test commands.

## Reproducibility

The repository includes no private photos, private fitted meshes, GNM weights, or credentials. End-to-end local testing used three of Google's official synthetic same-person sample images (from the official GNM dependency). Initial 2,000-step solve completed; a 1 mm synthetic 3D target produced three derived 2D observations. Refit completed 300 identity-only iterations in approximately 17 s including packaging on the tested Home CPU. All eight frozen parameter arrays were bitwise identical. Actual native geometry changed, original observations remained unchanged. This is a workflow regression, **not** human likeness acceptance.

## Attribution and license

FaceFit Editor MCP: Apache-2.0. Google GNM, GLR, GMR and official model weights are independent Apache-2.0 dependencies; see [GNM](https://github.com/google/GNM), [GNM Head v4](https://huggingface.co/google/gnm-v4), [GLR](https://huggingface.co/google/glr-v4) and [GMR](https://huggingface.co/google/gmr-v4). Cite the original GNM research when using the dependency. Use only images you are permitted to process and avoid publishing private biometric artifacts.
