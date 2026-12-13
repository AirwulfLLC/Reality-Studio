# Keystone in Slang

Keystone (MIT) refines camera poses and points with PyTorch on CUDA. Aertak keeps COLMAP for
features and matches, and ports Keystone's GPU part (about 2,200 lines) to Slang on the engine's own
GPU runtime, so alignment runs on any Vulkan or Direct3D 12 GPU without PyTorch.

| Keystone | Port |
|---|---|
| camera models, cameras | `shaders/sfm/camera.slang`: project, unproject, Jacobians |
| state | `src/engine/sfm/state.py`: poses, points, observations, segments by scan |
| triangulation | `shaders/sfm/triangulate.slang`: two-view, RANSAC per track, 4×4 Jacobi eigen |
| tracks | `shaders/sfm/tracks.slang` with the engine's sort and scan |
| bundle | `shaders/sfm/bundle.slang`, `src/engine/sfm/bundle.py`: Schur, dense Cholesky or PCG, LM |
| refinement | `src/engine/sfm/refine.py`: the rounds |

Precision: per-observation work in float32 with points kept near their cameras; the camera system
in float64 where the device has it, solved densely as Keystone does at these sizes; a numpy
float64 solver as the test reference.

Stages, each checked against Keystone on the same scenes:

1. cameras and residuals;
2. bundle adjustment;
3. triangulation and tracks;
4. the rounds, replacing `keystone_sfm` in `engine/survey/keystone_worker.py`;
5. alignment and training on Vulkan and on D3D12.

Feature finding and matching in Slang come after.

## Cameras (stage 1)

`shaders/sfm/camera.slang` treats SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV and
FULL_OPENCV (the two Aertak uses) as FULL_OPENCV with the unused terms at zero, parameters in
COLMAP's order. Kernels: `residuals`, `jacobians` (d residual / (w, t, intrinsics) and / point,
unweighted), `projectPoints`, `unprojectPixels` (COLMAP's Newton undistortion as Keystone runs it).
`engine.sfm.state.SceneState` holds the buffers and dispatches them; `engine.sfm.reference` is
the float64 numpy reference.

The pose is Keystone's: left update exp(w) R and translation t of cam_from_world, but about the
state's origin (the mean camera centre) rather than the world's; `world_rotation_jacobian` gives
Keystone's columns. Points and camera centres are stored as float pairs (hi + lo) relative to
that origin, so X − C keeps float32 precision at any distance from it.

Precision against float64: what is left is float32 arithmetic on the projection itself, a few
ulps of f·m: mean 3·10⁻⁵ px, at most about 2.5·10⁻⁷·f (2·10⁻⁴ px at f = 900, ~10⁻³ px at
f = 3500 at the image edge). Jacobians agree to ~10⁻⁵ relative. Both are far below matching
noise; `scripts/sfm/keystone_parity.py` measures them on a real alignment.

## Bundle adjustment (stage 2)

`engine.sfm.bundle.bundle_adjust(state, free_params, constant_pose, fixed_translation,
constant_camera, ...)` is Keystone's `bundle_adjust` on a `SceneState` whose observations are
sorted by point: soft-L1 loss, Ceres' Levenberg-Marquardt (radius, quality, function and gradient
tolerances, invalid steps), points eliminated by the Schur complement, the poses about the world
origin so Keystone's gauge (first image constant, one translation coordinate fixed) carries over.
`reference.bundle_adjust` is the float64 numpy version.

Per iteration, all on the GPU: residuals and Jacobians (float32); per point V and g_x; per image
part the column sums of J^T r and J_k² (summed per row in a fixed order); per point V⁻¹ (adjugate,
as Keystone); the reduced system U − W V⁻¹ Wᵀ, one workgroup per image pair summing its terms in
float64 and adding them to a Jacobi-scaled matrix in exact 64-bit fixed point (two 32-bit atomics
with carry, as D3D12 here has no 64-bit atomics); a blocked float64 Cholesky and the two
substitutions; the point steps and the model change. The host reads the cost, the largest
gradient entry, the model change and the camera step, and updates poses and intrinsics in
float64. `solver="iterative"` takes block-Jacobi PCG (Keystone's choice above ~25k parameters);
the dense path takes at most 4,096 camera parameters.

The float64 Schur complement is needed, not optional: points seen twice have a nearly singular V,
and U − W V⁻¹ Wᵀ then cancels below float32 (with float32 here the steps went astray and LM made
twice the iterations).

On Charlie - Gramsci (88 photos, ~97k observations; `scripts/sfm/bundle_parity.py` reruns each of
the 8 bundle adjustments of Keystone's alignment from the same start): same iteration counts,
final costs within 1.3·10⁻⁸ relative of Keystone's, camera centres within 0.2 mm, rotations within
10⁻⁵°, intrinsics within 1.3·10⁻⁴ relative, points within 0.4 mm (99th percentile). Time for the
8: Keystone 0.86 s, Slang 0.54 s on Vulkan and 0.57 s on D3D12 (RTX 4090), including the setup of
each call; an iteration takes ~7.5 ms against ~25 ms, the rest is per-call setup and the first
evaluation. Near a minimum float32 costs resolve about 2·10⁻⁶ of the cost, so a run can stop one
step before or after the float64 one when the function tolerance is 10⁻⁶; Aertak uses 10⁻⁴.
