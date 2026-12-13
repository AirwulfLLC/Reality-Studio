# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone's own GPU refinement (PyTorch, CUDA) over a survey's COLMAP matches: the reference
for ``keystone_slang.py`` and its fallback past the dense solver's size. Runs in Keystone's own
Python environment (see :mod:`engine.survey.keystone`), so it imports nothing from the trainer.

    python -P keystone_worker.py <job.json>

The survey's steps are ``keystone_survey.py``'s; this file only adjusts with ``keystone_sfm``."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch

import keystone_sfm.gpu.bundle as bundle
import keystone_sfm.gpu.refinement as rounds
import keystone_sfm.gpu.tracks as tracks
import keystone_sfm.gpu.triangulation as triangulation
from keystone_sfm.gpu.state import SceneState


def _shared():
    spec = importlib.util.spec_from_file_location("keystone_survey", Path(__file__).with_name("keystone_survey.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _shared()
Survey, ROUGH, FINE, say = S.Survey, S.ROUGH, S.FINE, S.say
OBS_PER_PHOTO, MIN_OBS_PER_PHOTO, FULL_LENS_PHOTOS = S.OBS_PER_PHOTO, S.MIN_OBS_PER_PHOTO, S.FULL_LENS_PHOTOS
RATIONAL_TERMS, MAX_CENTRE_SHIFT = S.RATIONAL_TERMS, S.MAX_CENTRE_SHIFT

GB = 2 ** 30
BYTES_PER_OBS = 9000
BASE_BYTES = 3 * GB


class Memory:
    """What the GPU has free, kept under a hard limit: Windows otherwise spills into system
    memory, which is many times slower."""

    def __init__(self, limit_gb: float) -> None:
        free, total = torch.cuda.mem_get_info()
        if limit_gb > 0:
            free = min(free, limit_gb * GB)
        self.free = free
        self.free_gb = free / GB
        self.usable = 0.9 * free
        torch.cuda.set_per_process_memory_fraction(min(1.0, self.usable / total))
        scale = min(1.0, max(0.05, (free / GB - 2.0) / 16.0))
        tracks.EDGE_BUDGET = int(2 ** 25 * scale)
        tracks.MERGE_BUDGET = int(2 ** 23 * scale)
        triangulation.ELEMENT_BUDGET = int(2 ** 24 * scale)
        triangulation.EIGH_BATCH = 2 ** 11
        bundle.PAIR_BUDGET = int(2 ** 27 * scale)
        bundle.DIRECT_MEMORY_FRACTION = 0.25 * self.usable / 32 / total

    def observations(self) -> int:
        return int(max(5e4, (self.usable - min(BASE_BYTES, 0.4 * self.usable)) / BYTES_PER_OBS))

    def photos(self) -> int:
        return max(50, self.observations() // OBS_PER_PHOTO)

    def adjust(self, *args, **kw):
        return adjust(*args, **kw)

    def dense_points(self, sv, photos, rot, pos, params, cams):
        return dense_points(sv, photos, rot, pos, params, cams, self)

    def peak_gb(self) -> float:
        return torch.cuda.max_memory_allocated() / GB


def build(scene: dict, opts) -> SceneState:
    model = {8: "OPENCV", 12: "FULL_OPENCV"}[scene["params"].shape[1]]
    state = SceneState(scene, model, torch.device("cuda"))
    state.max_angle_error = math.radians(opts.max_angle_error)
    state.min_triangulation_angle = math.radians(opts.min_triangulation_angle)
    state.max_reprojection_error = opts.max_reprojection_error
    free = state.model.free_indices
    state.model.free_indices = lambda *which: [i for i in free(*which) if i < RATIONAL_TERMS]
    return state


def seeded() -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(0)


def error_of(state: SceneState) -> float:
    kps, pts, _ = state.observations()
    return float(torch.sqrt(state.squared_errors(kps, state.xyz[pts])).mean()) if len(kps) else math.inf


def _adjust(sv, photos, rot, pos, params, stages, share: float, lens: bool):
    used, cams = np.unique(sv.cameras[photos], return_inverse=True)
    cams = cams.reshape(-1)
    chosen = sv.choose(photos, share)
    r, p, k = rot[photos], pos[photos], params[used]
    for opts, centre in stages:
        if centre and lens and k.shape[1] == 8:
            k = np.hstack([k, np.zeros((len(k), 4))])
        state = build(sv.scene(photos, chosen, r, p, k, cams), opts)
        torch.cuda.empty_cache()
        if not rounds.refine(state, lens, lens and centre, lens, seeded(), opts):
            raise RuntimeError("no points left after the adjustment")
        r, p = state.rotation.cpu().numpy(), state.centers().cpu().numpy()
        k = state.params.cpu().numpy()
        if not all(np.isfinite(v).all() for v in (r, p, k)) or bool(state.bogus_images().any()):
            raise RuntimeError("the adjustment diverged")
        size = sv.sizes[photos][np.unique(cams, return_index=True)[1]][:, ::-1]
        if (np.abs(k[:, 2:4] / size - 0.5) > MAX_CENTRE_SHIFT).any():
            raise RuntimeError("the lens came out unrealistic")
    seen = torch.bincount(state.image_of[state.point_of >= 0], minlength=len(photos)).cpu().numpy()
    return r, p, k, used, seen, error_of(state)


def adjust(sv, photos, rot, pos, params, stages, share: float, lens: bool = True):
    """Run the refinement ``stages`` (options, refine the lens centre) over ``photos``; out of
    memory, again with half the tracks."""
    for _ in range(4):
        try:
            return _adjust(sv, np.asarray(photos), rot, pos, params, stages, share, lens)
        except torch.cuda.OutOfMemoryError:
            share *= 0.5
        torch.cuda.empty_cache()
        say(f"not enough GPU memory, trying with {share * 100:.0f}% of the feature tracks")
    raise RuntimeError("not enough free GPU memory")


def dense_points(sv, photos, rot, pos, params, cams, mem: Memory):
    """Every feature track triangulated at the final cameras, in batches that fit the GPU:
    (points, one keypoint of each, mean error, observations)."""
    parts = max(1, math.ceil(sv.observations(photos) / min(1_200_000, mem.observations())))
    slot = np.minimum((sv.dice * parts).astype(int), parts - 1)
    xyz, at, errors, weights = [], [], [], []
    for k in range(parts):
        state = build(sv.scene(photos, (slot == k) & (sv.length >= 3), rot, pos, params, cams), FINE)
        tracks.triangulate_images(state, torch.ones(len(photos), dtype=torch.bool, device="cuda"), seeded())
        tracks.complete_tracks(state)
        tracks.merge_tracks(state)
        tracks.filter_points(state)
        state.kill_points(state.track_lengths() < 3)
        state.compact()
        kps, _, ptr = state.observations()
        if len(kps):
            errors.append(error_of(state))
            weights.append(len(kps))
            xyz.append(state.xyz.cpu().numpy())
            at.append(sv.kept[kps[ptr[:-1]].cpu().numpy()])
        del state, kps, ptr
        torch.cuda.empty_cache()
    if not xyz:
        raise RuntimeError("no points left after the adjustment")
    return np.concatenate(xyz), np.concatenate(at), float(np.average(errors, weights=weights)), sum(weights)


def main(path: str) -> None:
    job = json.loads(Path(path).read_text(encoding="utf-8"))

    def follow_parent() -> None:
        os.read(0, 1)
        os._exit(1)

    threading.Thread(target=follow_parent, daemon=True).start()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA graphics card")
    mem = Memory(float(job.get("memory_gb", 0.0)))
    sv = Survey(job)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    for n, photos in enumerate(sv.groups):
        np.savez(out / f"model_{n}.npz", **S.run_group(sv, photos, mem, job))


if __name__ == "__main__":
    main(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)
