# Four-stage production artifacts / 四阶段 MCP 制品接入协议

The four-stage resource is a separate MCP App for the same FaceFit server. It consumes
actual production artifacts authored by an Agent, not generated mock images or a replacement
for Google GNM / Blender. Raw references and project files stay in the configured private task
workspace. The app can open geometry only; missing candidates remain visibly unavailable.

## MCP entry points

1. Complete Stage 1 geometry fitting and publish an immutable `FaceFit-geometry-review-v1`
   artifact (binding the frozen `mesh_viewer` + multi-angle `original`, `clay_render`, and
   `clay_canny` views via SHA-256, with zero legacy 729-dot overlays).
2. Prepare the stage candidate(s) and manifest below in the workspace (using POSIX relative
   paths). Call `production_open(manifest=".../manifest-v001.json")`. Its MCP App resource
   `ui://facefit-production/review.html` presents all four stages.
3. When an Agent produces a new iteration, write new files with new candidate version IDs,
   then open the new manifest in the **same MCP server session**. The user presses
   “刷新候选” to refresh the App. Same-name version conflicts are rejected by the
   private `production-versions/` ledger; individual artifacts are re-hashed.
4. `production_status` reports available versions and explicit locks. Human feedback or
   approval calls `production_record_review` with the exact stage fingerprint. Independent
   designated verifiers can declare approval with their role and `confirmed=true` only
   after their actual acceptance. The server records declared provenance; it does not
   authenticate the reviewer's identity or infer visual quality. The next-stage approval
   is blocked until its exact upstream versions are approved. File records in
   `production-reviews/` are append-only and tied to candidate fingerprints.
5. `production_export_html(file=".../review.html")` writes an offline snapshot.
   It does not refresh when the manifest changes; offline review feedback downloads as
   JSON and must be passed to `production_record_review` with exact fields.

## Manifest (paths below are examples)

Every artifact reference is exactly `{"path":"relative/private/file","sha256":"64 lower-case hex digits"}`.
The examples use `REF` as that object, not a literal string. All paths are relative to
the MCP workspace, NOT the manifest's directory. Absolute paths, traversal outside
the workspace, bad hashes, stale approvals, and in-place version replacements are rejected.
The app embeds only the review images, local mesh/UV arrays and browser preview settings;
the video, Blender file and detailed solution are hashed, not sent to the App.

```jsonc
{
  "schema": "FaceFit-production-v1",
  "run_id": "subject-local",
  "version": "v001",
  "geometry_review": REF, // FaceFit-geometry-review-v1 JSON (mesh_viewer + clay/canny views)
  "stage2": REF,          // optional, candidate JSON below
  "stage3": REF           // optional, requires stage2 candidate
}
```

Each candidate document has:

```jsonc
{
  "schema": "FaceFit-stage-candidate-v1",
  "stage": 2,
  "version": "r001",
  "geometry_review_sha256": "sha256 from geometry_review",
  "source_video": REF,     // or source_video_reference for portable selected-frame snapshots
  "production_asset": REF, // actual local substrate state/project (Humanoit state JSON, .blend, etc.)
  "base_color": REF,       // actual UV Base Color PNG/JPEG, no baked lighting
  "uv": REF,               // native per-corner UV JSON (see below)
  "edge_shapes": REF,      // versioned artifact of makeup-edge masks/positions, NOT RGB
  "check_zones": REF,      // optional FaceFit-stage-checkzones-v1 aligned per-zone skin evidence
  "render_mode": "unlit_base_color",
  "canny_mode": "unlit_material_vs_video",
  "views": [
    {
      "id": "view-a", "time_sec": 2.3,
      "original": REF,
      "roi": [0.17,0.24,0.62,0.53], // x,y,width,height normalized wrt displayed source image
      "canny_comparison": REF, // symmetric unlit-material vs video Canny comparison
      "blender_render": REF // same-angle substrate unlit Base Color render (Humanoit/Blender; key kept for v1 compat)
    }
    // 2–20 unique view IDs; use same pose, reference crop and pixel alignment
  ]
}
```

Optionally supply roi_polygons (one or more normalized boundary rings in the displayed crop)
and a SHA-bound actual roi_mask file. The Image UI will trace those intended boundaries
instead of the fallback bounding rectangle. Optional original_full, blender_render_full,
canny_comparison_full, pose_parameters, verification_record references are also hash-checked.
edge_shapes is a JSON manifest with schema FaceFit-material-boundaries-v1, mask_layers
(list of actual mask file references), and contour_source (actual authored boundary data reference);
the server verifies every nested mask/contour hash rather than freezing only a registry file.

### Integrated Stage 2 3D Check Zones & Aligned Skin Support (`FaceFit-stage-checkzones-v1`)

A Stage 2 candidate may optionally attach `check_zones: REF` (`schema: "FaceFit-stage-checkzones-v1"`), generated by `build_stage2_check_zones` on top of backend-agnostic 3D Check Zones (`build_zones_from_anchors` / `project_check_zones`) and aligned skin-only emission renders (`compare_aligned_skin` / `score_aligned_zones`):

- Binds `triangles_sha256` to the frozen Stage 1 `mesh_viewer.triangles` and validates every `triangle_id`, zone mask, `support_mask`, `skin_render`, and `aligned_canny` via SHA-256.
- Enforces `official_score: null` and `approval: false` (diagnostic only; never auto-approves).
- Requires depth-occluded `skin_basecolor_emission_rgba` (e.g. Humanoit `skinOnly: true`) where non-skin meshes (eyeballs, oral cavity, garments) occlude depth without RGB bleed, and validates `render[:,:,3]==255` matches `frozen_coverage` pixel-for-pixel.
- Supports hole-invariant `masked_lab_dizenzo_canny` (or `masked_gray`) on identical source/model gradient support (`g_src == g_ren`), with occlusion-prone zones (`ear-*`) explicitly abstaining (`pending_occlusion`).
- In `ui://facefit-production/review.html`, Stage 2 renders interactive zone checkboxes, live 3D zone color overlays on the unlit WebGL head, cropped per-zone aligned Canny views, and an optional diagnostic readout clearly labeled non-approving. Legacy Stage 2 manifests without `check_zones` continue to render unchanged.

The Agent must verify that the reference and render use the same camera/expression/pose,
crop, resolution, and Canny settings. A hash proves content binding, not semantic truth.
Keep detailed comparable metrics, coverage, independent holdout evidence, ROI/Canny
parameters and provenance in the private production report. Stage 2 specifically
forbids drawing image lighting (shadow or specular highlights) into Base Color.
The browser preview is unlit color; the right-side Blender unlit render is supplied by
the actual producer. No numerical metric is put in the human panel.

Stage 3 uses the same candidate fields except `stage: 3`, with matching stage-2
`base_color`, `uv`, and `edge_shapes` hashes; unchanged original geometry.
It additionally requires `lighting_solution: REF` (actual validated/under-review
Blender lamp solution and luminance relationships), and `lighting: REF`
(browser-only preview configuration below). Its view rows contain
`id,time_sec,original,roi`, and optionally `candidate_edge_overlay: REF`. These are
suggested regions and candidate edges, not confirmed shadows. The user can provide
frame/region feedback, not mandatory nose-tip point identification. No automatic
lighting solution or validated lamp count is claimed.

## Portable selected-frame review snapshot

A private review snapshot can be transferred without the complete original video.
In this case remove source_video from each candidate and use source_video_reference
(a SHA-bound JSON artifact). It must use schema FaceFit-source-video-reference-v1,
availability omitted_review_snapshot, original_video_sha256 (original full file hash),
original_video_size_bytes, and frames (2–40 unique rows of source_frame integer,
time_sec and original_full artifact reference). Every candidate view must include its
source_frame and matching original_full reference and timestamp; each included full
original frame is hash-checked. The complete source video's SHA/length are declared
provenance, not locally verified when omitted. The app explicitly indicates that only
the selected original frames are available; new video frame selection and any
full-video check require the original complete video. The regular source_video
contract remains strict when the complete source is present.

The snapshot remains a versioned local review project with the actual Blender assets,
crops, comparisons and approved geometry record; it does not pretend to be a
complete video dataset or run new inference using missing media. Store it in a private
workspace; never upload the person's data to a code repository.

## Actual Blender UV bridge

The textured viewer reuses geometry vertices/normals/triangle order from the native
review (not an image billboard). The producer's mesh must preserve the original
vertex IDs and triangles, including UV seam loop values. Export the existing actual
mesh's per-corner UVs without changing or saving the blend:

```sh
blender -b actual-candidate.blend --python facefit_editor/blender_export_uv.py -- \
  --geometry-review /private/native-review.json \
  --object-name ExactMeshObject --output /private/new-uv-corners.json
```

The script checks native topology and reorders loops by exactly matching triangle
vertex IDs. It rejects ambiguous or nonmatching triangles. It does not verify
likeness and does not export textures. Use the actual agreed Base Color texture
asset separately. UV schema:

```jsonc
{"schema":"FaceFit-uv-corners-v1",
 "triangles_sha256":"SHA256 of decoded native review triangle uint16 LE bytes",
 "uv_f32le":"base64 of little-endian float32 u,v for each triangle corner in that order"}
```

A stage-3 light candidate in actual Blender camera/world coordinates may include preview_pose
as a FaceFit-reference-pose-preview-v1 JSON artifact. It binds geometry_review_sha256,
triangles_sha256, time_sec, and base64 float32 LE vertices/normals matching the native topology.
The coordinates are normalized and centered from the exact reference-frame pose used by the actual
Blender candidate; the lighting coordinate space must then be reference_pose_display (not
native_display). This avoids falsely applying camera-space lights to a rotated neutral mesh.
The actual geometry remains frozen; the pose is display-only.

Browser light preview schema:

```json
{"schema":"FaceFit-preview-lights-v1","coordinate_space":"native_display",
 "ambient":0.25,"lights":[
   {"type":"directional","vector":[-1,0.4,0.9],"energy":0.8}
 ]}
```

Directional vector points **towards** the light, not along casting rays; point vector
is the light position in the same normalized/centered native-display coordinate
frame as `mesh_viewer.frames.neutral.vertices`. Relative energy and ambient are
preview-only; this simple diffuse WebGL preview is not a physically calibrated
Blender Cycles reconstruction (no self-shadow solver). Publish actual Blender
lamp type/position/size/energy and validation in `lighting_solution`. Do not use
this browser shader as the stage-3 acceptance test. The Stage-2 preview uses direct
Base Color, no directional or point lights.

## Actual material grouping for eyes and oral surfaces

A stage-2 candidate may additionally specify material_preview as a
FaceFit-preview-materials-v1 JSON artifact, reusing the same native triangle order,
with triangles_sha256 and base_color_sha256 plus corners_f32le. This uses 4 little-endian
float32 values per native triangle corner: sRGB red/green/blue and mode (0 = sample
the exact Base Color texture, 1 = use actual vertex/solid pigment, 2 = explicitly
transparent shell omitted). Each triangle must have one consistent mode.
The browser preserves the actual eye pigment/solid oral colors when this artifact is
provided; it cannot reproduce transparent/specular or full PBR shading. The Stage-3
preview reuses the exact stage-2 material groups.

Use Blender read-only export helper facefit_editor/blender_export_preview_materials.py
with --geometry-review, --object-name, --base-color, --output and optional explicit
--transparent-material names. The exporter accepts direct actual skin image / vertex color /
unlinked Principled Base Color and explicitly designated transparent shells. It verifies the
linked image bytes against the exported Base Color, rejects unsupported shader graphs and
mismatched triangles, and never saves the opened blend. This optional browser data is not
a color freeze and is not a substitute for actual Blender render evidence.

## Verification

The public test fixture creates a synthetic sphere and generated test images; it
does not contain a real person, real video or production .blend. These verify
contract integrity and UI, not makeup or lighting quality.
Run:

```sh
python -m unittest discover -s tests -v
python tests/production_fixture.py workspace/synthetic-browser
node tests/browser_acceptance.mjs workspace/synthetic-browser/synthetic-fourstage.html workspace/synthetic-browser
```

Chrome browser acceptance uses an isolated headless profile (auto-detecting Chrome/Chromium/Edge on Windows, macOS, and Linux), verifies Clean-Cut Stage 1 Clay+Canny overlays (Mode C default, Mode A preset, zero legacy iframes or 729-dot controls), four-stage navigation, actual textured mesh rotation, lighting-preview changes, and ROI overlays. The MCP integration test uses real stdio calls and resource reading; the exported standalone HTML is also tested in Chrome. Actual private candidate rendering and approval remain separate.

The local-only simulated MCP App host test uses native Chrome plus the actual stdio server; it verifies publication of a new candidate, visible texture-pixel changes after Refresh, and persisted feedback. Run `python tests/browser_live_mcp.py workspace/synthetic-live-mcp`.

## Humanoit Backend & Stage 3 Solver (`humanoit_backend.py`, `gnm_humanoit_bridge.py`, `lighting_solver.py`)

Humanoit acts purely as a coupled parametric manipulation substrate behind FaceFit's own four-stage review frontend (`ui://facefit-production/review.html`), following the **Control-First, Data-Last** principle:

- `GnmHumanoitBridge` (`facefit_editor/gnm_humanoit_bridge.py`) calibrates GNM-to-Humanoit rigid alignment (locking canonical `stance="a"`), maps 51 ARKit facial expressions and gaze deterministically, and computes exact calibrated pinhole cameras (`camera_exact`) or rig neck/head Euler poses (`rig_pose`).
- `HumanoitBackendClient` connects over MCP stdio to a local Humanoit backend (`mcp/server.mjs`), drives native semantic controls (`body.*`, `anatomy.*`, `skin.*`, `appearance.*`), and retrieves SHA-256-verified orthogonal captures (`humanoit_review_capture`: `clay` / `unlit` / `unlit + skinOnly` depth-occluded emission / `realistic`).
- `build_stage2_check_zones` + `publish_humanoit_candidate` package aligned per-zone skin diagnostics (`FaceFit-stage-checkzones-v1`) and immutable `FaceFit-production-v1` manifests validated via `ProductionReview.open`.
- `solve_hybrid_video_lighting` / `estimate_corneal_catchlight_direction` / `solve_albedo_free_ratio_light` (`facefit_editor/lighting_solver.py`) implement the hybrid Stage 3 lighting solver: locking key azimuth/elevation from dark-iris-masked corneal specular catchlights (immune to beauty filters and softbox blur), solving albedo-free & exposure-invariant ambient/key energy ratios from cross-frame 3D triangle log-luminance ratios, mapping per-frame world-space light angles, and checking reversed-key orthogonality (retaining `solve_stationary_room_light` for backward compatibility).
- `sanitize_ue_glb` (`facefit_editor/ue_glb_sanitizer.py`) performs lossless source-side UE5 GLB packaging before Unreal Engine Interchange import: resamples any non-power-of-two embedded textures (e.g. `768×768` eye maps → `1024×1024`) to power-of-two for UE5 Mipmaps/Streaming, deduplicates material names, and consolidates compatible multi-mesh skinned nodes sharing identical skinning and 51 ARKit `targetNames` into a single multi-primitive glTF mesh so UE5 preserves the exact 51 native ARKit morph target names without 51→104 remapping hacks.

