# Keystone in Slang

Keystone (MIT) refines camera poses and points with PyTorch on CUDA. Aertak keeps COLMAP for
features and matches, and ports Keystone's GPU part (about 2,200 lines) to Slang on the engine's own
GPU runtime, so alignment runs on any Vulkan or Direct3D 12 GPU without PyTorch.

| Keystone | Port |
|---|---|
| camera models, cameras | `shaders/sfm/camera.slang`: project, unproject, Jacobians |
| state | `src/engine/sfm/state.py`: poses, points, observations, segments by scan |
| triangulation | `shaders/sfm/triangulate.slang`: two-view, RANSAC per track, 4×4 Jacobi eigen |
| tracks | `shaders/sfm/tracks.slang`, `src/engine/sfm/tracks.py` with the engine's scan |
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

## Triangulation and tracks (stage 3)

`engine.sfm.tracks.Tracks` holds the keypoints of all images, the correspondence graph (both
directions, in Keystone's order), the point of every keypoint and the points (double, world
coordinates) on the GPU, over the cameras of a `SceneState`. Its methods are Keystone's:
`create_points`, `triangulate_images`, `retriangulate`, `complete_tracks`, `merge_tracks`,
`filter_points`, `filter_negative_depth`, `max_track_angle`, `remove_dead`, `compact`, each
returning the number of changed observations. `reference.TrackState` is the float64 numpy port of
Keystone's functions, the test reference.

They run in Keystone's waves. Triangulation (`shaders/sfm/triangulate.slang`) is one 32-lane
workgroup per set: two-view DLT hypotheses, their support by angular error, the multi-view local
optimization of the inliers, the cheirality and angle checks, all in double; the 4×4 eigenvector
by cyclic Jacobi. Sets that wait (a lower reference claims a member), the ownership of keypoints
and the choice among candidates (smallest error, ties in Keystone's order) use 32-bit atomic
minima, lexicographic over the error's two words, so nothing needs sorting; new point ids come
from the engine's prefix scan in set order, as Keystone's. The host reads a few counters per wave.

DXIL here has no double sqrt or transcendental functions: square roots are a Newton-refined float
rsqrt, the angular error is atan(|r × x| / r·x) by its series (exact up to 0.24 rad, above every
threshold), and the angle tests compare cosines. Rays are a float undistortion polished by
Newton steps in double.

What differs from Keystone: sets above 15 members draw their 256 pairs from a hash of
(seed, call, set, pair), not torch's generator, so such a set can end on another hypothesis with
the same support; and merging re-evaluates rejected pairs instead of remembering them (they are
rejected again, as their positions do not change). Everything else is the same computation.

On Charlie - Gramsci (`scripts/sfm/tracks_parity.py`; `keystone_dump.py` records every track call
of Keystone's alignment, 48 calls over ~97k keypoints and ~346k correspondences, each rerun from
Keystone's state before it): the same results, observations and live points on all 48, and 100 %
identical tracks (every Keystone track has the same set of keypoints) on Vulkan and D3D12. Point
positions: median 5·10⁻⁹ m, 99th percentile 10⁻⁶ m, at most 7 µm (two-view points near the
angle limit, Jacobi against cuSOLVER), but for one 18-observation set whose random pairs landed
elsewhere (7 to 30 cm).

Time (RTX 4090, sum over the 48 calls):

| | calls | Keystone | Slang Vulkan | Slang D3D12 |
|---|---|---|---|---|
| triangulate_images | 4 | 0.766 s | 0.150 s | 0.142 s |
| merge_tracks | 12 | 0.176 s | 0.098 s | 0.102 s |
| filter_points | 8 | 0.072 s | 0.023 s | 0.022 s |
| complete_tracks | 12 | 0.064 s | 0.033 s | 0.033 s |
| retriangulate | 4 | 0.011 s | 0.010 s | 0.010 s |
| filter_negative_depth | 8 | 0.008 s | 0.013 s | 0.026 s |
| total | 48 | 1.10 s | 0.33 s | 0.34 s |

A warm `triangulate_images` of all 97k keypoints (9 waves, 21.5k sets in the first) takes 27 ms
against Keystone's 250 to 385 ms; the first call on a new `SceneState` adds ~50 ms of buffer
allocation. Calls with little work cost about 1 ms each, mostly the readback of their counters.
