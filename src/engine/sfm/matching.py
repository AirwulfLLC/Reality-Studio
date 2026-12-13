# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Matching and two-view geometry on the GPU (``shaders/sfm/match.slang``) with COLMAP's
settings: nearest neighbours of SIFT descriptors with the ratio test (0.8), distance (0.7) and
cross check, then per pair RANSAC for F and H (4 px, confidence 0.999) and COLMAP's choice of
configuration. Without a focal length prior on the GPU the epipolar model is F, not E."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.device import create_slang_session
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.sfm.features import Features
from engine.sfm.state import _Buffer

_SHADER = "sfm/match.slang"
ROWS = 64
MATCH_GROUP = 256
VERIFY_GROUP = 128
BLOCK = 1024
DEGENERATE, UNCALIBRATED, PLANAR_OR_PANORAMIC = 1, 3, 6


class MatchKernels(ComputePass):
    KERNELS = {name: (_SHADER, name) for name in ("nearest", "crossCheck", "verify")}


@dataclass
class MatchOptions:
    max_ratio: float = 0.8
    max_distance: float = 0.7
    max_error: float = 4.0
    min_inliers: int = 15
    max_h_inlier_ratio: float = 0.8
    seed: int = 0


@dataclass
class PairResult:
    """Raw matches (k, 2) of a pair (i, j), its inliers (rows of ``matches``), COLMAP's
    configuration, and F and H in pixels (image j's from image i's)."""
    matches: np.ndarray
    inliers: np.ndarray
    config: int
    F: np.ndarray
    H: np.ndarray


def _normaliser(width: float, height: float) -> np.ndarray:
    """T with T @ (x, y, 1) the normalised point: (x - centre) * 2 / max(width, height)."""
    s = 2.0 / max(width, height)
    return np.array([[s, 0, -0.5 * width * s], [0, s, -0.5 * height * s], [0, 0, 1.0]])


class Matcher:
    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, options: MatchOptions | None = None):
        self.commands, self.options = commands, options or MatchOptions()
        device = self.device = commands.runtime.device
        library = kernels if device.has_feature(spy.Feature.double) else KernelLibrary(
            device, create_slang_session(device, {"SFM_NO_DOUBLE": "1"}))
        self.k = MatchKernels(commands, library)._k
        self.b = {name: _Buffer(device, dtype, commands.runtime) for name, dtype in (
            ("best", "uint"), ("pairs", "uint4"), ("place", "uint"), ("matches", "uint2"), ("counts", "uint"),
            ("kp", "float2"), ("verify_pairs", "uint4"), ("norms", "float4"), ("scales", "float2"), ("results", "float"), ("flags", "uint"), ("keys", "uint"))}

    def match(self, features: list[Features], sizes: np.ndarray, pairs: np.ndarray,
              keys: np.ndarray | None = None) -> list[PairResult]:
        """Every pair (i, j) of ``pairs`` of the images with these features and (width, height).
        ``keys``: a number per pair that seeds its RANSAC (default: its index)."""
        counts = np.array([len(f.keypoints) for f in features], np.int64)
        kp_offset = np.concatenate([[0], np.cumsum(counts)])
        self.b["kp"].write(np.concatenate([f.keypoints[:, :2] for f in features] or [np.zeros((0, 2))])
                           .astype(np.float32).reshape(-1, 2))
        out = []
        pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
        keys = np.arange(len(pairs)) if keys is None else np.asarray(keys)
        for start in range(0, len(pairs), BLOCK):
            out += self._block(features, counts, kp_offset, np.asarray(sizes, float), pairs[start:start + BLOCK],
                               keys[start:start + BLOCK])
        return out

    def _block(self, features, counts, kp_offset, sizes, pairs, keys) -> list[PairResult]:
        o, b, k = self.options, self.b, self.k
        P = len(pairs)
        n, m = counts[pairs[:, 0]], counts[pairs[:, 1]]
        best_offset = np.concatenate([[0], np.cumsum(n + m)])
        b["best"].ensure(int(best_offset[-1]))
        b["pairs"].write(np.stack([best_offset[:-1], n, best_offset[:-1] + n, m], 1).astype(np.uint32))
        b["counts"].ensure(P)
        b["place"].ensure(P)
        b["matches"].ensure(1)
        with self.commands.recording("sfm_match"):
            for p, (i, j) in enumerate(pairs):
                if not n[p] or not m[p]:
                    continue
                for query, train, rows, cols, offset in ((i, j, n[p], m[p], best_offset[p]),
                                                         (j, i, m[p], n[p], best_offset[p] + n[p])):
                    self.commands.dispatch(k.nearest, "sfm_match", thread_count=[-(-int(rows) // ROWS) * MATCH_GROUP, 1, 1],
                                           query=features[query].descriptors, train=features[train].descriptors,
                                           best=b["best"].storage, n=int(rows), m=int(cols), offset=int(offset),
                                           max_ratio=float(o.max_ratio), max_distance=float(o.max_distance))
            self._cross(P, mode=0)
        self._wait()
        found = b["counts"].read(np.uint32, P).astype(np.int64)
        place = np.concatenate([[0], np.cumsum(found)])
        total = int(place[-1])
        b["place"].write(place[:-1].astype(np.uint32))
        b["matches"].ensure(total)
        b["flags"].ensure(total)
        b["results"].ensure(20 * P)
        ta = np.stack([_normaliser(*sizes[i]) for i in pairs[:, 0]]) if P else np.zeros((0, 3, 3))
        tb = np.stack([_normaliser(*sizes[j]) for j in pairs[:, 1]]) if P else np.zeros((0, 3, 3))
        centre = np.concatenate([sizes[pairs[:, 0]] / 2, sizes[pairs[:, 1]] / 2], 1)
        b["norms"].write(centre.astype(np.float32))
        b["scales"].write(np.stack([ta[:, 0, 0], tb[:, 0, 0]], 1).astype(np.float32))
        b["keys"].write((np.asarray(keys, np.int64) & 0xFFFFFFFF).astype(np.uint32))
        b["verify_pairs"].write(np.stack([place[:-1], found, kp_offset[pairs[:, 0]], kp_offset[pairs[:, 1]]], 1)
                                .astype(np.uint32))
        with self.commands.recording("sfm_verify"):
            self._cross(P, mode=1)
            for first in range(0, P, 65535):
                self.commands.dispatch(k.verify, "sfm_verify", thread_count=[min(P - first, 65535) * VERIFY_GROUP, 1, 1],
                                       kp=b["kp"].storage, matches=b["matches"].storage, pairs=b["verify_pairs"].storage,
                                       norms=b["norms"].storage, scales=b["scales"].storage, counts=b["counts"].storage,
                                       keys=b["keys"].storage, results=b["results"].storage, flags=b["flags"].storage, first=first,
                                       max_error=float(o.max_error), min_inliers=int(o.min_inliers), seed=int(o.seed))
        self._wait()
        matches = b["matches"].read(np.uint32, 2 * total).reshape(total, 2).astype(np.int64)
        flags = b["flags"].read(np.uint32, total)
        results = b["results"].read(np.float32, 20 * P).reshape(P, 20).astype(np.float64)
        out = []
        for p in range(P):
            rows = slice(place[p], place[p + 1])
            out.append(self._decide(matches[rows], flags[rows], results[p], ta[p], tb[p]))
        return out

    def _cross(self, P: int, mode: int) -> None:
        b = self.b
        for first in range(0, P, 65535):
            self.commands.dispatch(self.k.crossCheck, "sfm_match", thread_count=[min(P - first, 65535) * MATCH_GROUP, 1, 1],
                                   best=b["best"].storage, pairs=b["pairs"].storage, place=b["place"].storage,
                                   matches=b["matches"].storage, counts=b["counts"].storage, first=first, mode=mode)

    def _decide(self, matches, flags, result, ta, tb) -> PairResult:
        """COLMAP's configuration from the F and H inliers."""
        o = self.options
        f_in, h_in = (flags & 1) != 0, (flags & 2) != 0
        nf, nh = int(f_in.sum()), int(h_in.sum())
        F = tb.T @ result[:9].reshape(3, 3) @ ta
        H = np.linalg.solve(tb, result[9:18].reshape(3, 3) @ ta) if nh else np.zeros((3, 3))
        F = F / (np.linalg.norm(F) or 1.0)
        if H[2, 2]:
            H = H / H[2, 2]
        if nf >= o.min_inliers:
            if nh > o.max_h_inlier_ratio * nf:
                config, mask = PLANAR_OR_PANORAMIC, h_in if nh > nf else f_in
            else:
                config, mask = UNCALIBRATED, f_in
        elif nh >= o.min_inliers:
            config, mask = PLANAR_OR_PANORAMIC, h_in
        else:
            config, mask = DEGENERATE, np.zeros(len(flags), bool)
        return PairResult(matches, np.flatnonzero(mask), config, F, H)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)
