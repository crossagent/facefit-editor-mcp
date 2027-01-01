# FaceFit Editor MCP

Cross-platform, local, human-in-the-loop four-stage orthogonal face reconstruction review (**Windows / macOS / Linux**). Built on top of [Google GNM](https://github.com/google/GNM) for multi-view geometry/pose/expression inference and decoupled from any single 3D manipulation software (**Humanoit**, **MetaHuman**, **Blender**, etc.). It is **not** a Google product, a new face model, or a redistribution of GNM.

## Core Architecture: Orthogonal Fitting × Control-First Substrate

FaceFit separates **what is verified** (orthogonal visual/diagnostic gates) from **how the character is manipulated** (a coupled parametric substrate):

1. **Orthogonal Four-Stage Review Protocol (substrate-agnostic)**:
   - Independently inspect and freeze **Geometry → Unlit BaseColor Edges → Physical Lighting → Final LookDev**, never letting lighting confound material edges or geometry errors hide behind texture edits.
   - Automated diagnostics (multi-angle Canny Recall/Precision/F1, shading correlation) are **objective iteration signals for Agents only** (`official_score: null`, `approval: false`); **human visual acceptance is always authoritative**.
2. **Control-First, Data-Last（「Control 能解决的问题，绝对不要碰底层 Data」）**:
   - Prefer high-level semantic controls (`body.*`, `anatomy.*`, `skin.*`, `appearance.*`, light rig controls) on a coupled parametric substrate (such as Humanoit) so geometry, skeleton, 51 ARKit blendshapes, eyelids, lashes, and UVs update atomically without rigging/skinning breakage.
   - Never sculpt raw mesh vertices or paint static custom UV textures unless native parametric controls have demonstrably reached their expressive ceiling and human review explicitly approves a bounded residual fallback.

## Four-Stage Review Workflow / 四阶段制作审核

The MCP App (`ui://facefit-production/review.html`) displays real, immutable, SHA-256-verified production artifacts produced by an Agent across four stages:

1. **01 Geometry / 灰模 (`FaceFit-geometry-review-v1`)**
   - Dot-free rotatable 3D clay head (neutral + posed frames) paired with multi-angle photo/video overlays.
   - Defaults to **Mode C (`Photo + Clay Canny`)** for 1–2 px eye/brow/nose/lip/ear/silhouette verification, with a live **Clay Opacity slider (`0%–65%`)**, 1-click **Mode A (`Photo + 45% Clay`)** for volume/cheekbone/philtrum checks, and click-to-zoom lightbox.
   - *Legacy 41/351/729 dot overlays and manual dot-dragging UI have been clean-cut removed.*
2. **02 Texture Edges / 贴图边缘 (`FaceFit-stage-candidate-v1` + optional `FaceFit-stage-checkzones-v1`)**
   - Rotatable unlit BaseColor 3D head with live **3D Check Zone highlighting** (`brow-left/right`, `eye-left/right`, `lips`, `nose`, `ear-left/right`).
   - Supports **Aligned Skin-Only Support**: depth-occluded `skin_basecolor_emission_rgba` (eyeballs/teeth/non-skin occlude depth without RGB bleed) + hole-invariant **masked CIELAB Di Zenzo Canny** (`masked_lab_dizenzo_canny`) on pixel-identical gradient support (`g_src == g_ren`), with explicit `ear-*` occlusion abstention (`pending_occlusion`).
   - Freezes **UV layout and makeup boundary shapes/positions**, **not RGB**; strictly forbids baking shadows or specular highlights into BaseColor.
3. **03 Lighting / 光照**
   - Solves stationary room lighting jointly across multi-angle video frames on clean facial skin normals (`facefit_editor/lighting_solver.py`) while keeping Stage 1 geometry and Stage 2 BaseColor strictly frozen.
   - Includes a **Reverse-Lighting Orthogonality Gate** (mirroring the key light to verify shadows flip cleanly with 3D light direction, proving zero shadows were baked into BaseColor).
4. **04 Final Adjustment / 最终调整 & Delivery**
   - Reserved Stage 4 lookdev/hair/wardrobe entry. Before Unreal Engine 5 import, run `facefit-sanitize-glb input.glb output.glb` (`facefit_editor/ue_glb_sanitizer.py`) to enforce power-of-two textures (e.g. `768×768 → 1024×1024` eye maps) and merge compatible multi-mesh skinned nodes into a single multi-primitive mesh preserving all 51 exact native ARKit morph target names. Final delivery verifies skeletal + 51 ARKit facial animation in target runtime (e.g., UE 5.9) *after* Stages 1–3 are frozen, confirming Control-First edits preserved full rigging fidelity.

Detailed guides: [Chinese workflow](docs/production-workflow.zh-CN.md) · [Artifact & MCP API contract](docs/production-artifacts.md) · [Standalone 3D Check Zone add-on](docs/checkzone.md).

## Architecture Overview

```
Consented multi-angle photos & continuous video
    ↓ Google GLR + GMR + Fitter (once, local)
Immutable observations + multi-view camera/pose/expression
    ↓ GNM → Coupled Parametric Substrate (e.g. Humanoit, stance="a" + 51 ARKit)
Stage 1: Clay + Clay-Canny multi-angle overlay → human freeze
    ↓ Control-First native skin/makeup sliders + skinOnly depth-occluded capture
Stage 2: Per-Zone 3D Check Zones + Aligned Masked CIELAB Canny → human freeze
    ↓ Stationary multi-angle room light solve + Reverse-Lighting Orthogonality Gate
Stage 3: Gray clay & lit lighting verification → human freeze
    ↓ Stage 4 LookDev & target engine (UE5) skeletal/ARKit animation verification
```

All inference, rendering, and MCP review run locally. All file reads/writes enforce UTF-8 and POSIX workspace-relative paths for Windows/macOS/Linux portability. Private photos, projects, meshes, and review snapshots stay strictly outside source control.

## Install

Python 3.11+, Git, a WebGL browser (Chrome/Edge/Chromium), and Node.js 22+ (for Chrome acceptance tests / Humanoit backend).

```sh
git clone https://github.com/crossagent/facefit-editor-mcp.git
cd facefit-editor-mcp
python -m venv .venv
# Activate your virtual environment, then:
python -m pip install -e ".[engine]"
facefit-fetch-models --models /path/to/local/gnm-models
```

Or install lightweight MCP-only mode (pointing to an existing engine Python & GNM checkout):

```sh
python -m pip install -e .
facefit-editor --workspace /path/to/private/workspace --models /path/to/local/gnm-models --engine-python /path/to/engine/python --gnm-source /path/to/official/GNM
```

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

On Windows use `.venv/Scripts/facefit-editor.exe`. Hosts supporting MCP Apps render `ui://facefit-production/review.html` inline; all hosts can export self-contained offline snapshots via `production_export_html`.

## Key MCP Tools

- **GNM inference workflow**: `facefit_prepare`, `facefit_fit`, `facefit_job_status`, `facefit_list_candidates`, `facefit_export_paths`.
- **Four-stage review workbench**: `production_open`, `production_current`, `production_status`, `production_record_review`, `production_export_html`.
- **Optional standalone Check Zone server (`facefit-checkzone`)**: `checkzone_open`, `checkzone_evidence`, `checkzone_skin_evidence`, `checkzone_curve_evidence`, `checkzone_record_feedback`, `checkzone_export_html`.

## Verification

```sh
python -m unittest discover -s tests -v
python tests/production_fixture.py workspace/synthetic-browser
node tests/browser_acceptance.mjs workspace/synthetic-browser/synthetic-fourstage.html workspace/synthetic-browser
```

`tests/browser_acceptance.mjs` automatically detects Chrome/Chromium/Edge on Windows, macOS, and Linux (or honours `CHROME_PATH`). All public tests use purely synthetic geometry and images with zero private data.

## Attribution and license

FaceFit Editor MCP: Apache-2.0. Google GNM, GLR, GMR and official model weights are independent Apache-2.0 dependencies; see [GNM](https://github.com/google/GNM), [GNM Head v4](https://huggingface.co/google/gnm-v4), [GLR](https://huggingface.co/google/glr-v4) and [GMR](https://huggingface.co/google/gmr-v4). Use only images you are permitted to process and never commit private biometric assets.
