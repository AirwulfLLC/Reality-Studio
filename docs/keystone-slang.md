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
