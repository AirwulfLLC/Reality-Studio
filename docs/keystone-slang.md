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
| bundle | `shaders/sfm/bundle.slang`: residuals, Hessian blocks, Schur, block-Jacobi PCG, LM |
| refinement | `src/engine/sfm/refine.py`: the rounds |

Precision: per-observation work in float32 with points kept near their cameras; the camera system
solved by PCG, in float64 where the device has it; a numpy float64 solver for small systems and as
the test reference.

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
