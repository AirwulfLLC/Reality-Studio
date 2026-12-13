"""Keystone side of the parity check; runs in Keystone's own Python (``.recon-tools/keystone``).

    python -P keystone_dump.py <job.json> <out.npz>

Aligns the job's photos as ``engine/survey/keystone_worker.py`` does, then saves the final
SceneState with Keystone's residuals and Jacobians over it, and their timings; every bundle
adjustment of the alignment, its inputs, result and time, goes to ``<out>_bundles.npz``, and every
call of a track function (triangulation, completion, merging, filters) to ``<out>_tracks/``:
``scene_<s>.npz`` per SceneState, ``<n>_<function>.npz`` per call (state before and after)."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import keystone_sfm.gpu.bundle as bundle
import keystone_sfm.gpu.refinement as refinement

TRACK_FUNCTIONS = ("triangulate_images", "complete_tracks", "merge_tracks", "retriangulate", "filter_points",
                   "filter_negative_depth")

WORKER = Path(__file__).resolve().parents[2] / "src" / "engine" / "survey" / "keystone_worker.py"


def load_worker():
    spec = importlib.util.spec_from_file_location("keystone_worker", WORKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def timed(fn, repeats=20):
    fn()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def cpu(t):
    return t.detach().cpu().numpy()


def capture_bundles(calls: list) -> None:
    """Records each bundle_adjust of the refinement: inputs in Keystone's observation order, result
    and GPU time."""
    original = refinement.bundle_adjust

    def wrapped(state, free_params, constant_pose, fixed_translation=(), constant_camera=None,
                max_iterations=100, function_tolerance=1e-6, gradient_tolerance=1e-4):
        if constant_camera is None:
            constant_camera = torch.zeros(len(state.params), dtype=torch.bool, device=state.device)
        problem = bundle.Problem(state, free_params, constant_pose, fixed_translation, constant_camera)
        record = None
        if problem.num_points:
            rotation, translation, params, xyz = problem.get()
            record = dict(model=state.model.name, params=cpu(params), image_camera=cpu(state.camera),
                          rotations=cpu(rotation), translations=cpu(translation), points=cpu(xyz),
                          obs_image=cpu(problem.images), obs_point=cpu(problem.point_index),
                          obs_xy=cpu(state.xy[problem.keypoints]), free_params=np.asarray(free_params, np.int64),
                          constant_pose=cpu(constant_pose), constant_camera=cpu(constant_camera),
                          fixed=np.asarray(list(fixed_translation), np.int64).reshape(-1, 2),
                          max_iterations=max_iterations, function_tolerance=function_tolerance,
                          gradient_tolerance=gradient_tolerance)
        torch.cuda.synchronize()
        start = time.perf_counter()
        summary = original(state, free_params, constant_pose, fixed_translation, constant_camera,
                           max_iterations, function_tolerance, gradient_tolerance)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if record is not None:
            record.update(out_rotations=cpu(state.rotation), out_translations=cpu(state.translation),
                          out_params=cpu(state.params), out_points=cpu(state.xyz[problem.point_ids]),
                          iterations=summary["iterations"], initial_cost=summary["initial_cost"],
                          final_cost=summary["final_cost"], seconds=seconds)
            calls.append(record)
        return summary

    refinement.bundle_adjust = wrapped


def capture_tracks(folder: Path) -> None:
    """Records each track function the refinement calls: the state before and after, the result
    and the GPU time; the static scene (keypoints, matches, cameras) once per SceneState."""
    folder.mkdir(parents=True, exist_ok=True)
    scenes, counter = {}, [0]

    def points(state):
        return dict(point_of=cpu(state.point_of).astype(np.int32), xyz=cpu(state.xyz), alive=cpu(state.alive))

    def wrap(name, original):
        def wrapped(state, *args, **kwargs):
            if id(state) not in scenes:
                scenes[id(state)] = len(scenes)
                np.savez_compressed(
                    folder / f"scene_{scenes[id(state)]}.npz", model=state.model.name, image_camera=cpu(state.camera),
                    heights=cpu(state.heights), widths=cpu(state.widths), xy=cpu(state.xy),
                    counts=np.asarray(state.keypoints_per_image), matches=cpu(state.matches),
                    match_pair=cpu(state.match_pair), pair_images=cpu(state.pair_images),
                    registered=cpu(state.registered), max_angle_error=state.max_angle_error,
                    min_triangulation_angle=state.min_triangulation_angle,
                    max_reprojection_error=state.max_reprojection_error)
            record = dict(scene=scenes[id(state)], rotations=cpu(state.rotation), translations=cpu(state.translation),
                          params=cpu(state.params), **points(state))
            if name == "triangulate_images":
                record["images"] = cpu(args[0])
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = original(state, *args, **kwargs)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            after = {f"out_{k}": v for k, v in points(state).items()}
            np.savez_compressed(folder / f"{counter[0]:03d}_{name}.npz", result=int(result), seconds=seconds,
                                **record, **after)
            counter[0] += 1
            return result
        return wrapped

    for name in TRACK_FUNCTIONS:
        setattr(refinement, name, wrap(name, getattr(refinement, name)))


def main(job_path: str, out_path: str) -> None:
    calls = []
    capture_bundles(calls)
    capture_tracks(Path(str(Path(out_path).with_suffix("")) + "_tracks"))
    w = load_worker()
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    states = []
    build = w.build
    w.build = lambda scene, opts: states.append(build(scene, opts)) or states[-1]

    mem = w.Memory(float(job.get("memory_gb", 0.0)))
    sv = w.Survey(job)
    photos = sv.groups[0]
    counts = np.bincount(sv.cameras[photos])
    centre = int(counts[counts > 0].min()) >= w.FULL_LENS_PHOTOS
    have, room = max(1, sv.observations(photos)), mem.observations()
    per_photo = min(w.OBS_PER_PHOTO, max(w.MIN_OBS_PER_PHOTO, room // len(photos)))
    share = min(1.0, per_photo * len(photos) / have)
    start = time.perf_counter()
    r, p, k, used, seen, err = w.adjust(sv, photos, sv.rot.copy(), sv.pos.copy(), sv.params,
                                        [(w.ROUGH, False), (w.FINE, centre)], share)
    torch.cuda.synchronize()
    align_s = time.perf_counter() - start
    state = states[-1]
    print(f"aligned {len(photos)} photos in {align_s:.1f} s, {err:.3f} px, model {state.model.name}", flush=True)

    num_params = state.params.shape[1]
    problem = bundle.Problem(state, list(range(num_params)),
                             torch.zeros(state.num_images, dtype=torch.bool, device=state.device), (),
                             torch.zeros(len(state.params), dtype=torch.bool, device=state.device))
    values = problem.get()
    cost, weighted, w_camera, w_point = problem.evaluate(values, jacobians=True)

    rotation, translation, params, xyz = values
    rot = rotation[problem.images]
    point = xyz[problem.point_index]
    rotated = bundle.mv(rot, point)
    pixels, valid, d_point, d_params = state.model.project(params[problem.cameras], rotated + translation[problem.images],
                                                           True)
    residuals = torch.where(valid[:, None], pixels - state.xy[problem.keypoints], torch.zeros_like(pixels))
    j_camera = torch.cat((bundle.mm(d_point, -bundle.skew(rotated)), d_point, d_params), -1)
    j_point = bundle.mm(d_point, rot)

    t_res = timed(lambda: problem.evaluate(values, jacobians=False))
    t_jac = timed(lambda: problem.evaluate(values, jacobians=True))
    np.savez(out_path, model=state.model.name, params=cpu(state.params), image_camera=cpu(state.camera),
             rotations=cpu(state.rotation), translations=cpu(state.translation), points=cpu(xyz[problem.point_ids]),
             obs_image=cpu(problem.images), obs_point=cpu(problem.point_index), obs_xy=cpu(state.xy[problem.keypoints]),
             residuals=cpu(residuals), valid=cpu(valid), j_camera=cpu(j_camera), j_point=cpu(j_point),
             weighted=cpu(weighted), w_camera=cpu(w_camera), w_point=cpu(w_point), cost=float(cost),
             align_s=align_s, error=err, t_residuals=t_res, t_jacobians=t_jac,
             device=torch.cuda.get_device_name())
    np.savez(str(Path(out_path).with_suffix("")) + "_bundles.npz", count=len(calls),
             **{f"{i}_{k}": v for i, call in enumerate(calls) for k, v in call.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
