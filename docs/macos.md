# macOS (Apple Silicon) — status and roadmap

Goal: run Aertak Reality Studio natively on macOS with Apple Silicon, on **Metal** through
SlangPy's Metal backend — the same Slang compute shaders as on Vulkan/D3D12, compiled to
Metal Shading Language by the Slang compiler. No CUDA, no Rosetta, no MoltenVK.

## What works today (tested on an Apple M5 Max)

- **Training and rendering end to end on Metal**: splat rasterization forward and
  backward, compaction, scan, radix sort, densification, the live viewer, exports.
- **True Retina rendering** (since 0.3.0): the 3D view and the Studio interface render
  at full physical resolution, with the dock icon and the application name in the menu bar.
- The Studio interface, its web pages and the project queue run natively.
- Baseline validation (charlie-88, `docs/baseline.md`): alignment and training complete
  with the expected structure. Training reaches 23.29 dB PSNR on `main` — against the
  23.81–23.84 dB Vulkan/D3D12 reference — because of the int32 gradient fallback;
  pull request #19 (fp32 atomic accumulation) brings it to 23.64–23.67 dB.

## What does not work yet

- **Photo alignment (SfM) needs fp64**, which Metal does not implement in hardware. It is
  being ported through double-float (df64) emulation — fp64 as error-free float pairs — in
  pull request #12: the port is complete and validated end to end on an M5 Max, but correct
  numerics require precise floating-point compilation, which only works with Slang 2026.24
  or later (slangpy 0.43.1 bundles 2026.12). Until the PR lands, photos are aligned through
  the COLMAP import path described below.
- **No installer/package yet**: macOS users run from source (below). Packaging is planned —
  see issue #20 — once the feature set is complete.
- Auto-update is Windows-only; timestamp query pools are unavailable in slang-rhi's Metal
  backend (a profiler test fails, training is unaffected); the viewer's shader hot-reload
  is inert on every backend until slangpy fixes its file watcher.

## Running on macOS from source

Requirements: macOS on Apple Silicon, Python 3.13, Xcode with the **Metal Toolchain**
component (Slang compiles shaders through Apple's `metal` compiler — without it every
pipeline creation fails with `pass-through compiler not found`):

```
xcodebuild -downloadComponent MetalToolchain
```

Then:

```bash
git clone https://github.com/MiroRavaProj/Aertak-Reality-Studio.git
cd Aertak-Reality-Studio
python3.13 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/aertak studio
```

For correct Studio UI rendering, slangpy currently needs two small patches built from
source — see "Studio UI slangpy patches" below.

## Preparing a scene with COLMAP 4.x (until the df64 port lands)

`brew install colmap` gives COLMAP 4.x (CPU-only). The engine's importer reads
`sparse/0/text/*.txt` first and supports only PINHOLE / SIMPLE_PINHOLE cameras, and
COLMAP 4.x renamed several CLI options. A working pipeline for drone photos:

```
colmap feature_extractor --database_path database.db --image_path images \
  --ImageReader.single_camera 1 --ImageReader.camera_model PINHOLE --FeatureExtraction.use_gpu 0
colmap exhaustive_matcher --database_path database.db            # few photos
# or, for video frames (continuous path):
colmap sequential_matcher --database_path database.db --SequentialMatching.overlap 30
colmap mapper --database_path database.db --image_path images --output_path sparse
mkdir -p sparse/0/text
colmap model_converter --input_path sparse/0 --output_path sparse/0/text --output_type TXT
```

Then `python -m engine.frontend.app --scene <folder> --iters N` trains on Metal with the
live viewer. Verified on an M5 Max with 18 DJI drone photos (5280x2970): all registered,
~90 it/s at downsample 4, reconstruction visible in the viewer. For usable quality, video
frames (2 fps extraction, ~600 frames) give far denser coverage than a handful of photos.

Viewer controls: left-drag pan, right-drag orbit, wheel zoom, WASD/QE fly.

## Metal-specific engine details

1. **Gradient accumulation in fp32 atomics** (pull request #19): Metal has no 64-bit
   integer atomics, so the fixed-point integer fallback quantizes gradients coarsely.
   Apple GPUs implement fp32 atomic add in hardware, and the trainer uses it instead —
   this is where most of the baseline improvement above comes from.
2. **Indirect dispatch**: slang-rhi implemented `dispatchComputeIndirect` for Metal only
   after the pin in slangpy 0.43.1, where it is a silent no-op. A startup probe
   (`backend/compute/indirect.py`) detects support; where missing, indirect dispatches
   flush the batch, read the group counts back and record an equivalent direct dispatch.
   The native path returns automatically once slangpy ships the fix (merged upstream in
   slang-rhi PR #800).
3. **`WavePrefixCountBits`** is not implemented by slang's Metal target;
   `wavePrefixCountBits` in `common/waves.slang` reimplements it from `WaveActiveBallot`
   + `countbits`.
4. **VRAM budget** is probed through the Metal framework
   (`recommendedMaxWorkingSetSize` / `currentAllocatedSize` via libobjc, no PyObjC) in
   `backend/platform/macos.py`.
5. onnxruntime on macOS runs the sky-mask network on CPU; CoreML execution provider is
   the Apple-native acceleration, optional.

## Studio UI slangpy patches

The studio UI (imgui_bundle) requires two fixes to slangpy, saved in
`patches/slangpy-metal-imgui-fixes.patch`:

1. **`Viewport has non-positive width or height` / black panel**: in
   `sgl::ui::Context::draw()` the viewport and projection used the `io.DisplaySize` of
   libsgl's *internal* imgui context, which is 0x0 when rendering *external* draw data
   (imgui_bundle). The fix uses `draw_data->DisplaySize` and
   `draw_data->FramebufferScale`. A real upstream bug, reproducible with the official
   test `slangpy/tests/device/test_external_imgui.py` on Metal. Proposed upstream as
   https://github.com/shader-slang/slangpy/pull/1333.
2. **Explicit `IMGUI_ENABLE_STB_TRUETYPE`** in `imgui_config.h` (since imgui 1.92 the
   stb loader is opt-in).

### Rebuilding the patched libsgl

```bash
git clone https://github.com/shader-slang/slangpy /tmp/slangpy-src
cd /tmp/slangpy-src
git submodule update --init --recursive   # ESSENTIAL: the `data` submodule
git lfs install && git lfs pull           # holds the fonts via Git LFS!
cd data && git lfs pull && cd ..
git apply /path/to/patches/slangpy-metal-imgui-fixes.patch
cmake --preset macos-arm64-clang
cmake --build --preset macos-arm64-clang-release
cp build/macos-arm64-clang/Release/libsgl.dylib .venv/lib/python3.13/site-packages/slangpy/
```

**Warning**: without the `data` submodule + `git lfs pull`, the embedded fonts are
131-byte LFS pointer files and the internal UI fails with
`stbtt_GetFontOffsetForIndex(): FontData is incorrect` — a misleading error.

## HiDPI rendering details

The viewer renders in physical framebuffer pixels end-to-end — surface, rasterization
and UI layout — so text and the scene are full-resolution on Retina displays. Input
coordinates are scaled once at the event entry point. The framebuffer scale is chosen by
`framebuffer_scale()` in `src/engine/frontend/viewer/ui/scale.py`:

1. `window.content_scale`, where slangpy exposes it (after 0.43.1);
2. otherwise the screen's backing scale factor through AppKit (`pyobjc-framework-Cocoa`,
   a darwin dependency);
3. when neither is readable the Retina framebuffer is disabled as a whole
   (`GLFW_COCOA_RETINA_FRAMEBUFFER=FALSE`, a glfw hint that must precede the first
   window) and everything renders at logical size — correct but not sharp — with the UI
   scale pinned to base dpi.

**Known limitation**: the scale is read once at startup from the main screen. Moving the
window between a Retina and a non-Retina display leaves the rendering at the startup
scale until the viewer is restarted.

## Design notes (history)

**Why not MLX**: the trainer does not use autograd at all. Rasterization forward and
backward, Adam, densification, sorting and scanning are hand-written compute kernels with
manual derivatives and fixed-point/fp32-atomic gradient accumulators. Rewriting them for
MLX would mean a new engine, slower and less precise (fixed-point atomics, wave-wide
algorithms and tiled rasterization have no MLX equivalent). Metal compute through Slang
is the Apple-native path: same kernels, same memory model.

**The Slang version critical path** (solved): kernels using wave intrinsics failed to
compile with Slang ≤ 2026.5.x (the entry-point parameter struct was emitted by value in
the kernel signature, which the Metal compiler rejects). Fixed in Slang 2026.12 — the
reason `pyproject.toml` requires slangpy 0.43.1. The migration off the legacy
`spy.NDBuffer` API removed in slangpy 0.43 was the bulk of the porting work.
