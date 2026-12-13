"""Keystone side of the parity check; runs in Keystone's own Python (``.recon-tools/keystone``).

    python -P keystone_dump.py <job.json> <out.npz>

Aligns the job's photos as ``engine/survey/keystone_worker.py`` does, then saves the final
SceneState with Keystone's residuals and Jacobians over it, and their timings."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import keystone_sfm.gpu.bundle as bundle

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


def main(job_path: str, out_path: str) -> None:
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
    cpu = lambda t: t.detach().cpu().numpy()  # noqa: E731
    np.savez(out_path, model=state.model.name, params=cpu(state.params), image_camera=cpu(state.camera),
             rotations=cpu(state.rotation), translations=cpu(state.translation), points=cpu(xyz[problem.point_ids]),
             obs_image=cpu(problem.images), obs_point=cpu(problem.point_index), obs_xy=cpu(state.xy[problem.keypoints]),
             residuals=cpu(residuals), valid=cpu(valid), j_camera=cpu(j_camera), j_point=cpu(j_point),
             weighted=cpu(weighted), w_camera=cpu(w_camera), w_point=cpu(w_point), cost=float(cost),
             align_s=align_s, error=err, t_residuals=t_res, t_jacobians=t_jac,
             device=torch.cuda.get_device_name())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
