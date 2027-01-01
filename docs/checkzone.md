# 3D Check Zone review (optional)
Install the checkzone extra and run facefit-checkzone --workspace <private-task-root> --zone-dir <zone-artifacts> --curve-dir <curve-artifacts> --production-manifest <workspace-relative manifest> --integrity-manifest <workspace-relative lock>. This retains the production MCP and adds a zone-specific reviewer. Paths and all assets are local; never put user pictures, geometry, pose, videos, manifests, screenshots or scores in source control. The code repository contains only synthetic fixture generation and implementation.

The FaceFit-3d-check-zone-v1 document binds native geometry and ordered triangles, semantic seed vertex IDs and geodesic radius. Stage 2 (material) and Stage 3 (lighting) remain independent. Per-zone mask and evidence are immutable. Use/exclude feedback is not an approval. Multi-select, all and clear are display-only; no candidate score/visibility/pose changes. Ear/external occlusion requires explicit review and abstains.

--source-manifest <workspace-relative FaceFit-checkzone-source-v1 file> optionally enables actual draft editing. The initial FaceFit-checkzone-artifact-lock-v1 supplies production_manifest_sha256, source_manifest_sha256, zone_files and curve_files maps (relative artifact path → SHA-256). The source manifest binds geometry_sha256, fixed canny_policy (thresholds, gaussian kernel+sigma, radius_px), and frames with stage, unique frame, original and pose references {path,sha256}, plus optional model render {path,sha256,crop_xyxy}. Paths are private workspace-relative. Source pose carries exact original native positions, camera matrices, and observed landmark projection, checked numerically before use. Missing actual render is pending, not synthesized.

Confirmed size/range and enabled region requests create an independent draft. Preview and cancellation never write. Reprojection computes full native mesh depth with perspective-correct interpolation, fixed original Canny computed before mask, individual diagnostic data and independent auxiliary curves. Source-specific external occlusion is still pending human review. The review UI refreshes to newly computed draft only after the tool succeeds; return to original version is available. Offline snapshots only export edit requests. Neither an auxiliary curve score nor an edit is production approval.

### Stage 2 skin BaseColor evidence (v002 candidate)

The original Check Zone projection and scores are preserved as the legacy
benchmark. A separate optional skin evidence mode is enabled by supplying
`--skin-manifest INPUT.json --skin-output NEW_DIRECTORY` to the existing
`facefit-checkzone` executable. The workspace-relative output directory must
not exist; create a new evidence directory for each review, not an overwrite.
The same legacy flags (including `--source-manifest`) still apply.

The input manifest uses schema `FaceFit-skin-basecolor-v002-input`, with
`zone_sha256`, `projection_sha256`, `geometry_sha256` and a list of Stage 2
frames. Each frame has the original frame ID, locked `pose_sha256`, hashed
workspace-relative `source` RGB and `render` RGBA image references, and
binary `visible_skin` and `frozen_coverage` references. All share an identical
unscaled `input_crop_xyxy` viewport in the original image coordinate space;
the first two images are full viewport images, the masks cover the specified
crop. Supply `render_mode: skin_basecolor_emission_rgba` and
`support_origin: frozen_material_role_visibility`. The renderer must output
only the skin material role in emission, retaining non-skin surface
occlusion without its color. Freeze coverage from independent geometry and
material visibility, not from candidate skin RGB. Optional externally reviewed
binary `source_visibility` may narrow the common support, but unresolved
source occlusion and shadow/highlight attribution remain pending.

The normalized masked Gaussian and local-plane derivatives avoid generating
edges from a black/white alpha hole; source and model use exactly the same
valid gradient support, then intersect each immutable projected 3D zone.
Candidate alpha is validated against the frozen coverage; changed coverage
is rejected. Raw Canny remains distinct from auxiliary fitted curves.
`checkzone_skin_evidence` is a separate benchmark, diagnostic-only,
with no official score or automatic approval. The interface marks missing
skin passes and drafts pending instead of falling back to old full-render
Canny. The unrestricted 3D preview can still show eyeballs; the comparison
image is skin-only. Stage 3 is unaffected.

In Stage 2 skin mode, the Canny comparison is one row with independent
raw/auxiliary tabs (raw by default); it does not combine raw and curve scores.

The skin-only benchmark deliberately uses its own masked grayscale Canny
(3 × 3 Gaussian, local-plane support and fixed 40/100 thresholds). It does
not override the existing `lab_dizenzo_bilateral` or `gray_gaussian` policies
for legacy Check Zone projection or Stage 3. The Stage 2 skin evidence
consumer uses hashed projection artifacts and the production mesh contract,
not a particular head-solving backend. As before, skin emission RGBA and
independently frozen material-role masks must be supplied by the caller;
this does not add or replace a geometry/fitting backend.
