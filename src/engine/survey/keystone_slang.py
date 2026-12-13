# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone's adjustment in Slang (``engine.sfm``) on the engine's own GPU runtime, Vulkan or
D3D12, in process and without PyTorch. Same steps as ``keystone_worker.py``
(``keystone_survey.run_group``); one device, command recorder, kernel library and SceneState
serve every scene of the survey.

Sizes follow Keystone's worker from the GPU's free memory (DXGI here, CUDA there): the share of
tracks, the chunk size, and the largest reduced system solved densely; larger ones take the
implicit conjugate gradients, so no number of photos is too many."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from engine.backend.compute.device import create_device
from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.memory import free_bytes
from engine.sfm.refine import Options, bogus_images, configure, refine, squared_errors
from engine.sfm.state import SceneState
from engine.sfm.tracks import Tracks
from engine.survey import keystone_survey as S

GB = 2 ** 30
BYTES_PER_OBS = 9000  # Keystone's worker's sizes, so that both choose the same shares and solvers.
BASE_BYTES = 3 * GB
UNKNOWN_FREE_GB = 8.0


class SlangAdjuster:
    """``keystone_survey.Adjuster`` on engine.sfm."""

    def __init__(self, backend: str = "vulkan", memory_gb: float = 0.0,
                 stopped: Callable[[], bool] = lambda: False) -> None:
        self.device = create_device(backend)
        self.commands = CommandRecorder(GpuRuntime(self.device))
        self.kernels = KernelLibrary(self.device)
        self.state: SceneState | None = None
        self.stopped = stopped
        free = free_bytes(self.device)
        free = UNKNOWN_FREE_GB * GB if free is None else free
        if memory_gb > 0:
            free = min(free, memory_gb * GB)
        self.free_gb, self.usable = free / GB, 0.9 * free
        self.direct_max = int(math.sqrt(0.25 * self.usable / 32))  # Keystone's direct_max_size.

    def close(self) -> None:
        self.state = None
        self.device.close()

    def observations(self) -> int:
        return int(max(5e4, (self.usable - min(BASE_BYTES, 0.4 * self.usable)) / BYTES_PER_OBS))

    def photos(self) -> int:
        return max(50, self.observations() // S.OBS_PER_PHOTO)

    def _options(self, opts) -> Options:
        return Options(**vars(opts), direct_max=self.direct_max)

    def peak_gb(self) -> float:
        return 0.0

    def build(self, scene: dict, opts) -> Tracks:
        """Keystone's SceneState of ``scene`` as a Tracks over the shared SceneState."""
        if self.stopped():
            raise S.Stopped("stopped")
        params = np.asarray(scene["params"], np.float64)
        model = {8: "OPENCV", 12: "FULL_OPENCV"}[params.shape[1]]
        poses = np.asarray(scene["poses"], np.float64)
        rotations = np.transpose(poses[:, :3, :3], (0, 2, 1))
        translations = -np.einsum("nij,nj->ni", rotations, poses[:, :3, 3])
        groups = np.asarray(scene["groups"]).reshape(-1)
        if self.state is None:
            self.state = SceneState(self.device, model, params, groups, rotations, translations, np.zeros((0, 3)),
                                    np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), commands=self.commands,
                                    kernels=self.kernels)
        else:
            self.state.reset(model, params, groups, rotations, translations)
        keypoints = scene["keypoints"]
        offsets = np.concatenate([[0], np.cumsum([len(k) for k in keypoints])])
        verified = scene["verified"]
        pair_images = np.array([(i, j) for i, j, _ in verified], np.int64).reshape(-1, 2)
        matches = np.concatenate([m + offsets[[i, j]] for i, j, m in verified]) if verified \
            else np.zeros((0, 2), np.int64)
        match_pair = np.repeat(np.arange(len(verified)), [len(m) for *_, m in verified])
        tracks = Tracks(self.state, keypoints, matches, match_pair, pair_images, scene["sizes"])
        configure(tracks, self._options(opts))
        return tracks

    def error_of(self, tracks: Tracks) -> float:
        keypoints, points, _ = tracks.observations()
        if not len(keypoints):
            return math.inf
        xyz = tracks.read()[1]
        return float(np.sqrt(squared_errors(tracks, keypoints, xyz[points])).mean())

    def adjust(self, sv: S.Survey, photos, rot, pos, params, stages, share: float, lens: bool = True):
        photos = np.asarray(photos)
        used, cams = np.unique(sv.cameras[photos], return_inverse=True)
        cams = cams.reshape(-1)
        chosen = sv.choose(photos, share)
        r, p, k = rot[photos], pos[photos], params[used]
        for opts, centre in stages:
            if centre and lens and k.shape[1] == 8:
                k = np.hstack([k, np.zeros((len(k), 4))])
            tracks = self.build(sv.scene(photos, chosen, r, p, k, cams), opts)
            if not refine(tracks, lens, lens and centre, lens, self._options(opts), S.RATIONAL_TERMS):
                raise RuntimeError("no points left after the adjustment")
            s = tracks.state
            r, k = s.rotations.copy(), s.params.copy()
            p = -np.einsum("nji,nj->ni", s.rotations, s.translations)
            if not all(np.isfinite(v).all() for v in (r, p, k)) or bogus_images(tracks).any():
                raise RuntimeError("the adjustment diverged")
            size = sv.sizes[photos][np.unique(cams, return_index=True)[1]][:, ::-1]
            if (np.abs(k[:, 2:4] / size - 0.5) > S.MAX_CENTRE_SHIFT).any():
                raise RuntimeError("the lens came out unrealistic")
        point_of = tracks.read_point_of()
        seen = np.bincount(tracks.image_of[point_of >= 0], minlength=len(photos))
        return r, p, k, used, seen, self.error_of(tracks)

    def dense_points(self, sv: S.Survey, photos, rot, pos, params, cams):
        parts = max(1, math.ceil(sv.observations(photos) / min(1_200_000, self.observations())))
        slot = np.minimum((sv.dice * parts).astype(int), parts - 1)
        xyz, at, errors, weights = [], [], [], []
        for k in range(parts):
            tracks = self.build(sv.scene(photos, (slot == k) & (sv.length >= 3), rot, pos, params, cams), S.FINE)
            tracks.triangulate_images(np.ones(len(photos), bool))
            tracks.complete_tracks()
            tracks.merge_tracks()
            tracks.filter_points()
            tracks.kill_short(3)
            tracks.compact()
            keypoints, _, ptr = tracks.observations()
            if len(keypoints):
                errors.append(self.error_of(tracks))
                weights.append(len(keypoints))
                xyz.append(tracks.read()[1])
                at.append(sv.kept[keypoints[ptr[:-1]]])
        if not xyz:
            raise RuntimeError("no points left after the adjustment")
        return np.concatenate(xyz), np.concatenate(at), float(np.average(errors, weights=weights)), sum(weights)


def run(job: dict, say: Callable[[str], None] = S.say, backend: str = "vulkan",
        stopped: Callable[[], bool] = lambda: False) -> list[dict]:
    """The models of the job's photo groups, the biggest first (``keystone_worker.main``'s)."""
    try:
        sv = S.Survey(job)
    except SystemExit as error:
        raise RuntimeError(str(error)) from None
    gpu = SlangAdjuster(backend, float(job.get("memory_gb", 0.0)), stopped)
    try:
        return [S.run_group(sv, photos, gpu, job, say) for photos in sv.groups]
    finally:
        gpu.close()
