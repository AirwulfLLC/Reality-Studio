# Keystone in Slang

Keystone (MIT) refines camera poses and points with PyTorch on CUDA, over features and matches
from COLMAP's CUDA build. Aertak ports all of the GPU work, from the photos to the aligned
cameras, to Slang on the engine's own GPU runtime, so alignment runs on any Vulkan or Direct3D 12
GPU without CUDA or PyTorch. Everything is in `src/engine/sfm` and `shaders/sfm`; the references
and parity scripts are in `scripts/sfm`.

| Keystone | Port |
|---|---|
| camera models, cameras | `shaders/sfm/camera.slang`: project, unproject, Jacobians |
| state | `src/engine/sfm/state.py`: poses, points, observations, segments by scan |
| triangulation | `shaders/sfm/triangulate.slang`: two-view, RANSAC per track, 4×4 Jacobi eigen |
| tracks | `shaders/sfm/tracks.slang`, `src/engine/sfm/tracks.py` with the engine's scan |
| bundle | `shaders/sfm/bundle.slang`, `src/engine/sfm/bundle.py`: Schur, dense Cholesky or implicit PCG, LM |
| refinement | `src/engine/sfm/refine.py`: the rounds |
| survey steps, chunks | `src/engine/sfm/survey.py`, run by `src/engine/sfm/align.py` |
| COLMAP SiftGPU | `shaders/sfm/sift.slang`, `src/engine/sfm/features.py` |
| COLMAP matching, verification | `shaders/sfm/match.slang`, `src/engine/sfm/matching.py` |
| COLMAP database | `src/engine/sfm/database.py`, filled by `src/engine/sfm/correspondences.py` |
| COLMAP/GLOMAP mapper (fallback) | `src/engine/sfm/mapper.py`: a global start for the rounds |
| COLMAP image_undistorter | `src/engine/sfm/undistort.py` |

Precision: per-observation work in float32 with points kept near their cameras; the camera system
in float64 where the device has it, solved densely as Keystone does at these sizes; a numpy
float64 solver as the test reference.

Stages, each checked against Keystone on the same scenes:

1. cameras and residuals;
2. bundle adjustment;
3. triangulation and tracks;
4. the rounds, replacing `keystone_sfm` in the survey (`engine/sfm/align.py`);
5. any number of photos;
6. features and matches, replacing COLMAP's extractor and matcher;
7. a start from the matches alone and the undistortion, replacing COLMAP's mapper and
   undistorter: nothing in Aertak runs COLMAP or CUDA any more.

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
float64. Above `direct_max` camera parameters, or with `solver="iterative"`, the step comes from
conjugate gradients on the implicit Schur complement instead (see "Any number of photos").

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

## The rounds (stage 4)

`engine.sfm.refine` is Keystone's `refinement.py` on `Tracks` and `SceneState`: per round,
triangulation of the registered images, then COLMAP's IterativeGlobalRefinement (completion,
merging, re-triangulation, then up to three times: bundle adjustment, completion and merging,
filtering, until under 0.1 % of the observations change), each connected component with its own
gauge, shared cameras refined once per round over all. Before each bundle adjustment the host
reads `point_of` and sorts the observations by point; the observed points go to the
`SceneState` and come back after it on the GPU (`exportPoints`, `importPoints`). Registering
images without a pose is not ported: Aertak starts every photo from its GPS and gimbal.

`engine.sfm.align` runs the survey's steps (`engine.sfm.survey.run_group`, shared
with Keystone's worker: track choice, chunks, rough and fine stages, all points, colours) in
process on Vulkan or D3D12, with one device, kernel library, command recorder and `SceneState`
(`reset`) for every scene. `Keystone.refine` uses it, so the survey no longer needs Keystone's
PyTorch environment, for any number of photos. Keystone's worker
(`scripts/sfm/keystone_worker.py`, in its own Python from `scripts/sfm/keystone_env.py`) is only
the reference of the parity scripts.

On Charlie - Gramsci (`scripts/sfm/rounds_parity.py`, against `keystone_worker.py`): the same
88 photos, 96,068 adjusted observations at 0.6212 px, and 37,834 points at 0.6998 px on both
backends; camera centres within 0.16 mm (Vulkan) and 0.25 mm (D3D12) of Keystone's, rotations
within 10⁻⁵°, focal length and principal point within 10⁻³ px, distortion within 2·10⁻⁷.

Time in seconds (RTX 4090). Cold is the first alignment in a process; most of its extra time is
compiling the shaders (about 0.5 s while building the first scene) and creating their pipelines.

| step | Keystone | Vulkan cold | Vulkan warm | D3D12 cold | D3D12 warm |
|---|---|---|---|---|---|
| start (torch and CUDA, or device) | 0.17 | 0.26 | | 0.37 | |
| survey (database, tracks) | 0.05 | 0.05 | 0.06 | 0.05 | 0.04 |
| adjustment, rough + fine | 2.08 | 1.96 | 0.84 | 2.33 | 0.77 |
| all points | 0.39 | 0.35 | 0.34 | 0.23 | 0.23 |
| colours | 0.23 | 0.22 | 0.21 | 0.19 | 0.20 |
| total | 2.92 | 2.84 | 1.45 | 3.17 | 1.25 |

Keystone's process also spends about 1.8 s importing PyTorch (4.7 s wall). Warm, the
bundle adjustments take 0.48 s against Keystone's 0.91 s and the track functions 0.12 s
against 0.70 s.

## Any number of photos

Keystone has no photo limit: it sizes everything from the GPU's free memory, and above a dense
size it solves the camera system iteratively. The port does the same, without CUDA.

- Free memory: DXGI's budget minus usage for the device's adapter
  (`engine.backend.compute.memory`, any vendor on Windows; 8 GB assumed elsewhere). From it, as
  Keystone's worker: the tracks' share and the chunk size (photos adjusted at once), and
  `direct_max = sqrt(usable / 128)` camera parameters (about 13k on 24 GB).
- Up to `direct_max` (and at most 16,000, the dense buffers' 2 GiB): the dense Cholesky. Above
  4,096 rows its substitutions keep the vector in global memory (`cholSolveGlobal`).
- Above: Keystone's `_solve_iterative`. Conjugate gradients on the implicit Schur complement
  `(U + D) x − W V⁻¹ Wᵀ x`, never formed (`schurPoint` per point, then the image parts' sums).
  Block-Jacobi preconditioner as Ceres' SCHUR_JACOBI: a 6×6 block per pose and one per camera's
  intrinsics, with W summed per point within a block (`blockPart`, `blockInvert`). Eta 0.1,
  Ceres' Q-ratio stop, at most 200 steps, recorded 8 at a time between reads of the stop flag.
  Memory grows with the observations, not with the square of the photos.
- Dispatches over D3D12's 65,535 groups a dimension use two-dimensional grids (tracks kernels,
  slot assembly) or grid-stride loops (dense clear and convert).

`Keystone.refine` therefore no longer falls back to Keystone's PyTorch worker.

On Charlie - Gramsci with the iterative solve forced on both sides (`rounds_parity.py
--direct-max 1`): the same 96,069 adjusted observations and 37,833 points; mean errors within
10⁻⁴ px; camera centres within 0.06 mm of Keystone's on D3D12, and within 5.3 mm (2.1 mm median)
on Vulkan, where the inexact steps (eta 0.1) take a slightly different path. Time in seconds
(RTX 4090):

| | Keystone | Vulkan warm | D3D12 warm |
|---|---|---|---|
| bundle_adjust | 5.10 | 1.30 | 1.32 |
| adjust | 6.23 | 1.66 | 1.61 |
| total | 7.02 | 2.24 | 2.08 |

## Features and matches (stage 6)

COLMAP's CUDA build is used by Keystone only for SiftGPU extraction and matching; verification
runs on its CPU. The port does all three on the GPU, with COLMAP's settings, and writes COLMAP
4.2's database (cameras, rigs, frames, GPS priors, keypoints, descriptors, matches, two-view
geometries), so COLMAP itself can still read it for comparison.

- SIFT (`sift.slang`): image doubled, 3 levels per octave, σ 1.6, peak 0.02/3, edge 10, up to two
  orientations, 4×4×8 descriptors, L1-root bytes. As SiftGPU: whole levels from the coarsest until
  6,000 features, then at most 9,000 by size; angles counter-clockwise with y up. The pyramid,
  detection, orientations, selection and descriptors stay on the GPU; only the per-level counts
  and the chosen keypoints are read back, and the descriptors stay on the GPU for matching.
- Matching (`match.slang`): brute force on 8-bit dot products (`dot4add_u8packed`), ratio 0.8,
  distance 0.7, cross-check. Verification per pair: F (7 points) and H (4 points) by RANSAC
  with adaptive trials (100 to 10,000, confidence 0.999, 4 px), refined on the inliers; configs as
  COLMAP's without intrinsics: UNCALIBRATED, PLANAR_OR_PANORAMIC or DEGENERATE. Not ported:
  the calibrated (E) test and watermark detection; Keystone uses neither.
- Camera: OPENCV, one per group of photos, focal length from the EXIF 35 mm equivalent
  (`f35 · diagonal / 43.27`), else 1.2 × the longest side.
- Any number of photos: at most 2 GiB of descriptors stay on the GPU (about 1,800 photos);
  pairs are matched in id order, in blocks whose photos fit, reloading evicted descriptors from
  the database. Each pair's RANSAC is seeded by its pair id, so results do not depend on blocks.
- The database grows: photos with features and pairs already verified are kept; their stored
  descriptors are uploaded only when a new pair needs them.

On Charlie - Gramsci (88 photos, 1,519 pairs, RTX 4090): 376,207 raw matches and 355,295
inliers, against COLMAP's 375,905 and 359,224; 1,076 pairs with at least 15 inliers against
1,065. 74% of keypoints lie within 0.5 px of COLMAP's, descriptor cosine median 0.998.
Aligned by Keystone in Slang on either database: all 88 photos, 0.70 px; camera centres within
3.0 cm (median, 15 cm max) once the GPS frame is fitted, GPS residual 0.13 m. COLMAP's own mapper
also reads the database (88 photos, GPS residual 0.20 m). Results repeat exactly run to run on each backend. Time
in seconds of the survey's steps (RTX 4090):

| | COLMAP (CUDA) | Vulkan | D3D12 |
|---|---|---|---|
| features | 3.6 | 2.2 | 1.8 |
| matching | 2.4 | 1.6 | 1.0 |

The whole alignment, from reading the photos to the undistorted scene, takes 7.8 s on Vulkan and
7.1 s on D3D12. Vulkan is slower because slangpy reads host memory at about 220 MB/s there (0.4 s
of descriptors here), against several GB/s on D3D12.

## Start from the matches, undistortion (stage 7)

Keystone starts from the photos' GPS and gimbal angles. Without them (or if that start fails, or
with `--survey-aligner global`), and for any folder of photos in the hub, `mapper.py` finds a
start from the matches alone, then the same rounds refine it:

- relative pose of every verified pair: essential matrix by RANSAC (OpenCV, 2 px) on points
  normalised by the prior lens, then the pose with most points in front;
- rotations: maximum spanning tree, then iteratively reweighted least squares in so(3); pairs
  more than 5° off are dropped;
- with GPS: the world rotation that best turns the pairs' baselines onto the GPS ones, and the
  GPS positions as centres;
- without GPS: LiGT (Cai et al. 2021) on tracks of the pose-consistent matches: centres as the
  smallest eigenvector of a linear system, views more than 3° off dropped and solved again;
- the largest connected set of photos goes to the rounds, which only use pixel and angle
  thresholds, so the arbitrary scale does not matter.

On Charlie the start takes 0.3 s with GPS, 0.6 s without; after the rounds all 88 photos are
registered at 0.70 px, and the centres are within 0.4 mm (median, 3 mm max) of the gimbal start's.
The start is rougher (rotations 3.5° median from the truth with
the prior lens) but the rounds converge from it.

Undistortion (`undistort.py`) computes the same PINHOLE camera as COLMAP's image_undistorter
(largest view with no blank pixels, then the size limit) and warps each photo there with bilinear
sampling, saved at JPEG quality 98 as COLMAP does: identical cameras, 0.013 mean pixel difference,
0.48 s for 88 photos against 0.94 s. The warp is a remap table per camera run by OpenCV in
threads; JPEG decoding and encoding dominate and are CPU work either way, so a GPU warp would only
add a readback per photo.

The hub's reconstruction of a folder of photos runs the same parts: features of the full photos,
all pairs (or each with the next ten), the start without GPS, the rounds, then undistortion at
full size. Charlie: 12.9 s, all 88 photos, centres within 3 cm (median) of the survey's.
