# macOS (Apple Silicon) port — status and roadmap

Goal: run Aertak Reality Studio natively on macOS with Apple Silicon, on **Metal** through
SlangPy's Metal backend — the same Slang compute shaders as on Vulkan/D3D12, compiled to
Metal Shading Language by the Slang compiler. No CUDA, no Rosetta, no MoltenVK.

## A note on MLX

MLX was evaluated as the native Apple ML framework and is **not** the right tool for this
engine: the trainer does not use autograd at all. Rasterization forward and backward,
Adam, densification, sorting and scanning are hand-written compute kernels with manual
derivatives and fixed-point gradient accumulators (see `src/engine/backend/`). Rewriting
them for MLX would mean a new engine, slower and less precise than the one being ported
(fixed-point atomics, wave-wide algorithms and tiled rasterization have noMLX equivalent
abstraction). Metal compute through Slang *is* the Apple-native path: kernels run
unchanged on the GPU, in the same memory model as the other backends.

## What already works (branch `macos-metal`)

- SlangPy's `DeviceType.metal` enumerates and opens Apple GPUs (tested: Apple M5 Max).
- `src/engine/backend/compute/device.py`: `metal` backend registered; Apple adapters are
  detected by name (`vendor_id` is 0x0 through Metal) and treated as wide-wave
  (Apple SIMD groups are 32 lanes) and as the preferred adapter.
- `src/engine/backend/platform/macos.py`: VRAM budget probe through the Metal framework
  (`recommendedMaxWorkingSetSize` / `currentAllocatedSize` via libobjc, no PyObjC).
  Measured 28.1 GiB on the test machine, matching Metal's own accounting.
- `aertak.gpucheck`, `aertak.config`, `aertak.start`, `aertak.crash`, Studio's settings
  panel and the engine CLI are Metal-aware; probe order on macOS is Metal only.
- A platform-independent path-safety fix in `aertak.projects.inside` (Windows-style
  drive paths and `..\` traversal are now refused everywhere, not only on Windows).

## The blocker: Slang version, not the engine

`python -m aertak.gpucheck metal` gets as far as creating the device, allocating viewer
resources and loading the model, then fails compiling the first kernels. Root cause,
reduced to a minimal repro:

```slang
[shader("compute")]
[numthreads(64, 1, 1)]
void k(StructuredBuffer<uint> input, RWStructuredBuffer<uint> output, uniform uint scale)
{
    output[0] = input[0] + scale + WaveGetLaneIndex();   // any wave intrinsic does it
}
```

With any wave intrinsic reachable, Slang ≤ 2026.5.x emits the entry-point parameter
struct **by value** in the kernel signature:

```metal
[[kernel]] void k(uint _builtinWaveLaneIndex_0 [[thread_index_in_simdgroup]],
                  EntryPointParams_0 entryPointParams_1, ...)   // rejected
```

which the Metal compiler refuses: `invalid type 'EntryPointParams_0' for input
declaration in a kernel function` / `type 'uint' cannot be used in struct of
resources/colors`. Without wave intrinsics the same shader compiles fine — the engine's
`initWaveLanes()` pattern is what triggers it, so nearly every kernel is affected.

**This is fixed in Slang 2026.12 and later** (verified with 2026.12 and 2026.24.1: the
params struct is correctly emitted as `constant EntryPointParams* [[buffer(0)]]`).

The pin `slangpy==0.42.0` bundles Slang **2026.5.2** — too old. `slangpy==0.43.1`
bundles **2026.12** and passes the repro on Metal. Therefore:

### Required step 1 — migrate the engine to SlangPy 0.43.x (the critical path)

SlangPy 0.43 removed the legacy `NDBuffer` type ("Native reflection, binding, and
tensor overhaul") — the reason `pyproject.toml` pins 0.42.0. Usage is concentrated:

- `src/engine/backend/memory/buffers.py` — 84 of ~106 references, the resource layer
  (`NativeNDBuffer`, `NativeNDBufferDesc`, `Shape` from `slangpy.core.native`).
- Small uses in `memory/arena.py`, `sfm/tracks.py`, `sfm/state.py`, `densify/*`,
  `optimize/*`, `compute/algorithms.py`, `compute/gpu.py`, `compute/passes.py`.

The migration is mostly mechanical: `spy.NDBuffer` → `spy.Tensor` (`Tensor.zeros` /
`Tensor.empty` with dtype/shape/usage), and the labeled-buffer construction in
`_make_labeled_ndbuffer` re-expressed over the 0.43 native tensor API. What needs care:
binding semantics for `inout` parameters, cursor reads/writes of individual elements
(used by Adam state and sort bookkeeping), and `.storage` access used by the memory
budget accounting. GPU tests (`pytest -m gpu`) validate the migration on Vulkan/D3D12
before Metal is even involved — this part is platform-independent and reviewable upstream.

### Required step 2 — Metal toolchain on the host

Slang compiles MSL source with Apple's `metal` command-line compiler, located through
`xcrun`. Xcode alone is not enough: the *Metal Toolchain* component must be present:

```
xcodebuild -downloadComponent MetalToolchain
```

Without it every pipeline creation fails with `pass-through compiler not found`
(E52002). The installer/first-run check should detect this and say exactly that.

### Known remaining work after that

- Fixed-point fallback: Metal has no 64-bit integer atomics. The engine already falls
  back to `FIXED_POINT_INT32` where atomics are missing — verify the fallback triggers
  correctly through SlangPy's Metal feature reporting, and validate training numerics
  against the Vulkan reference (`pytest -m gpu`, `tools/perfgs`).
- Wave width: Apple SIMD groups are 32 lanes and truly reported; `wide_waves()` accepts
  them. Tile/raster kernels written for 32/64 should be audited once they run.
- onnxruntime on macOS runs the sky-mask network on CPU; CoreML execution provider is
  the Apple-native acceleration, optional.
- Installer/packaging: `installer/` is a Windows C# bootstrapper; macOS needs its own
  (a signed `.app` or a documented pip install). The service/tray/single-instance code
  already has POSIX fallbacks that mostly cover macOS — audit `aertak/service.py`,
  `aertak/tray.py`, `aertak/single.py`, `aertak/update.py` (auto-update is Windows-only).
- imgui-bundle and fastapi already support macOS.

## Experiment log (for the record)

- Swapping slangpy 0.42.0's bundled `libslang-compiler` for 2026.24.1 fixes the wave
  codegen but breaks slangpy's own shader library (`slangpy/slang/*.slang` uses type
  system features whose meaning changed across 19 Slang releases, e.g. `E30019` in
  `staticarray.slang`'s matrix extension). Not viable; the 0.43 migration is the way.
- `libsgl` links `@rpath/libslang-compiler.0.<ver>.dylib` by filename; any swapped dylib
  must be re-signed ad-hoc (`codesign -s -`) or macOS kills the process with `Killed: 9`.
- Environment used: macOS 27.x, Xcode 27.x + Metal Toolchain 27C47, Python 3.13, Apple M5 Max.


## Status after the slangpy 0.43 migration (update)

The migration to slangpy 0.43.1 is done and the port is functional:

- **gpucheck renders correctly on Metal** (Apple M5 Max): splat rasterization
  forward and backward, compaction, scan and radix sort all work.
- GPU test suite: **359 passed / 28 failed** (was all-failing before).
- Training loop runs end to end.

### Metal-specific fixes in the tree

1. **Indirect dispatch**: slang-rhi only implemented `dispatchComputeIndirect`
   for Metal after the pin in slangpy 0.43.1, where it is a silent no-op. A
   startup probe (`backend/compute/indirect.py`) detects support; where missing,
   indirect dispatches flush the batch, read the group counts back and record an
   equivalent direct dispatch — correct at the price of a queue sync each. The
   native path returns automatically once slangpy ships the fix (already merged
   upstream in slang-rhi PR #800).
2. **`WavePrefixCountBits`** is not implemented by slang's Metal target (it is
   the only missing wave intrinsic); `wavePrefixCountBits` in
   `common/waves.slang` reimplements it from `WaveActiveBallot` + `countbits`.
3. **No 64-bit atomics**: Metal correctly falls back to `FIXED_POINT_INT32`;
   tests are now format-aware instead of hardcoding int64/65536.
4. **Hot reload disabled on Metal**: slangpy's watcher non-deterministically
   invalidates live reflection objects there.

### Known limitations / remaining work

- **SfM shaders do not compile on Metal**: `sfm/tracks.slang` (and friends) use
  `double` bit manipulation (`asuint(double, lo, hi)`), and Metal shading
  language has no fp64 at all. Porting SfM to Metal needs a numerical redesign
  (double-float emulation or int64 fixed point) — a separate, upstream-worthy
  project. Photos can still be processed through the COLMAP import path.
- Timestamp query pools are unavailable in slang-rhi's Metal backend
  (`SLANG_E_NOT_AVAILABLE`), so the mutation-timing profiler test fails;
  training itself is unaffected.
- Two marginal tests fail on int32 fixed-point quantization tolerance
  (`test_removal_cost_matches_rendering_without_each_splat`) and one
  regularization gradient check — under investigation.

## df64 SfM port (update — second phase)

Metal has no fp64 hardware and slang silently demotes `double` arithmetic to fp32
there, so `shaders/sfm` (triangulation, tracks, bundle adjustment — all in fp64 by
design, as COLMAP) cannot run correctly. The chosen path is double-float emulation:
each fp64 value as the unevaluated sum of two fp32s (~48 significant bits), using
Dekker/Knuth error-free transforms.

### What is done and validated

- `shaders/common/df64.slang`: complete arithmetic (add/sub/mul/div/sqrt), comparisons,
  vector types `df64_2/3/4` with operator overloads, implicit scalar conversions and
  exact integer construction. Ported code keeps its expression shape under
  `typealias real = df64` vs `= double` — same source serves both paths.
- Runtime-validated on Apple M5 Max: relative error ~1e-15 against host fp64
  references (add/mul/div/sqrt), i.e. fp64-equivalent for SfM's noise floor.
  Cancellation note: near-cancelling pairs amplify operand rounding — df64 carries
  5 bits fewer than fp64, so the floor is ~32x fp64's; irrelevant for SfM.
- `triangulate.slang` and `tracks.slang` ported: all 37+1 entry points compile clean
  for Metal with `-DSFM_DF64` *and* for SPIR-V with native doubles (unchanged codegen).
  `splitBits` for the atomic lexicographic minimum reorders canonical (hi, lo) pairs
  with the standard total-ordering flip for signed floats.

### The toolchain requirement

The error-free transforms are algebraically eliminated by Metal's fast-math compiler
mode. slang passes `-fno-fast-math` for `-fp-mode precise` only since slang 2026.24-ish;
slangpy 0.43.1 (latest release) bundles 2026.12 where precise mode does not reach the
Metal compiler. **df64 therefore requires a slangpy release newer than 0.43.1** (main
already pins slang 2026.24 and works — validated via a local source build).
Graceful degradation is required upstream: where precise fp64 emulation is unavailable,
SfM must refuse Metal cleanly rather than compute fp32-precision garbage.

Building slangpy main on macOS arm64 (for local development):
`cmake --preset macos-arm64-clang -DPython_EXECUTABLE=<venv python>` then
`cmake --build --preset macos-arm64-clang-release` (needs ninja, libcst, numpy in the
build python; the built `slangpy/` package directory can be copied into the venv).
The same build also carries slang-rhi's indirect-dispatch fix: the engine's probe
then passes and the readback fallback disables itself, as designed.

### What remains (in order)

1. `bundle.slang` / `match.slang`: add the `SFM_DF64` branch to their existing
   `real` typealias blocks. bundle needs a df64 3x3 matrix type (rows, constructor,
   mat-vec mul) and `vector<real,2>` spelled as a struct — the deepest port.
2. Host packing: numpy float64 <-> interleaved hi/lo float32 pairs at every SfM
   buffer write/read (align/bundle/tracks/mapper/matching). One packing helper,
   format selected per device.
3. Session wiring: `create_slang_session` gains precise fp mode when `SFM_DF64`
   is in the defines; sfm module define selection becomes three-way
   (native double / df64 / fp32 fallback).
4. Validation: the `test_sfm_*` suite against the fp64 references, then the full
   mapper end-to-end on a photo set.
