# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""SIFT features on the GPU (``shaders/sfm/sift.slang``) with COLMAP's settings: the image
doubled (first octave -1), three levels an octave, peak threshold 0.02 / 3, edge threshold 10,
two orientations, L1-root descriptors as bytes. Like SiftGPU under COLMAP, whole levels are kept
from the coarsest down until ``max_features`` is reached; above ``hard_max`` the largest ones
stay. Keypoints are COLMAP's (x, y, a11, a12, a21, a22), the image's corner at (0, 0); descriptors
match SiftGPU's for the same keypoint."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import slangpy as spy

from engine.backend.compute.gpu import CommandRecorder
from engine.backend.compute.kernels import KernelLibrary
from engine.backend.compute.passes import ComputePass
from engine.data.sky import at_points
from engine.sfm.state import _USAGE, _Buffer

_SHADER = "sfm/sift.slang"
S = 3
LEVELS = S + 3
SIGMA0 = 1.6
MIN_OCTAVE_SIZE = 16
CAPACITY = 1 << 18
HISTOGRAM = 16 * 16


class SiftKernels(ComputePass):
    KERNELS = {name: (_SHADER, name) for name in ("upsample", "blur", "downsample", "detect", "orient", "choose",
                                                     "describe", "reorder")}


@dataclass
class Features:
    """Keypoints (n, 6) on the host; descriptors (n x 128 bytes) in a GPU buffer, None when n = 0."""
    keypoints: np.ndarray
    descriptors: spy.Buffer | None

    def read_descriptors(self) -> np.ndarray:
        if self.descriptors is None:
            return np.zeros((0, 128), np.uint8)
        return self.descriptors.to_numpy().view(np.uint8)[:128 * len(self.keypoints)].reshape(-1, 128)


@dataclass
class SiftOptions:
    max_features: int = 6000
    hard_max: int = 9000
    peak_threshold: float = 0.02 / S
    edge_threshold: float = 10.0


class Sift:
    """Features of one image at a time on ``commands``' device, reusing its buffers."""

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, options: SiftOptions | None = None):
        self.commands, self.options = commands, options or SiftOptions()
        self.device = commands.runtime.device
        self.k = SiftKernels(commands, kernels)._k
        self.b = {name: _Buffer(self.device, dtype, commands.runtime) for name, dtype in (
            ("image", "float"), ("tmp", "float"), ("pyramid", "float"), ("keypoints", "float4"),
            ("levels", "uint"), ("oriented", "float2"), ("counters", "uint"), ("octaves", "uint4"),
            ("histogram", "uint"), ("chosen", "uint"), ("placed", "float4"), ("placed_level", "uint"),
            ("raw", "uint"), ("order", "uint"))}

    def _octaves(self, width: int, height: int) -> list[tuple[int, int, int]]:
        out, offset, w, h = [], 0, 2 * width, 2 * height
        while min(w, h) >= MIN_OCTAVE_SIZE:
            out.append((offset, w, h))
            offset += LEVELS * w * h
            w, h = w // 2, h // 2
        return out

    def extract(self, gray: np.ndarray, sky: np.ndarray | None = None) -> Features:
        """The features of a float image in [0, 1], without those in its ``sky`` (see
        :mod:`engine.data.sky`); their descriptors stay on the GPU."""
        height, width = gray.shape
        o, b, k = self.options, self.b, self.k
        octaves = self._octaves(width, height)
        b["image"].write(np.ascontiguousarray(gray, np.float32).ravel())
        self.middle = 4 * width * height
        b["tmp"].ensure(2 * self.middle)
        pyramid = b["pyramid"].ensure(octaves[-1][0] + LEVELS * octaves[-1][1] * octaves[-1][2])
        b["octaves"].write(np.array([(*x, 0) for x in octaves], np.uint32))
        b["counters"].write(np.zeros(4, np.uint32))
        b["histogram"].write(np.zeros(HISTOGRAM, np.uint32))
        for name, count in (("keypoints", CAPACITY), ("levels", CAPACITY), ("oriented", 2 * CAPACITY),
                            ("chosen", 2 * CAPACITY), ("placed", 2 * CAPACITY), ("placed_level", 2 * CAPACITY)):
            b[name].ensure(count)
        sigmas = SIGMA0 * 2.0 ** ((np.arange(LEVELS) - 1) / S)
        tmp = b["tmp"].storage
        with self.commands.recording("sfm_sift"):
            w0, h0 = octaves[0][1], octaves[0][2]
            self.commands.dispatch(k.upsample, "sfm_sift", thread_count=[w0, h0, 1], image=b["image"].storage,
                                   out=tmp, w=width, h=height)
            self._blur(tmp, 0, pyramid, 0, w0, h0, float(np.sqrt(sigmas[0] ** 2 - 1.0)))
            for index, (base, w, h) in enumerate(octaves):
                if index:
                    prev_base, pw, ph = octaves[index - 1]
                    self.commands.dispatch(k.downsample, "sfm_sift", thread_count=[w, h, 1], pyramid=pyramid,
                                           src_base=prev_base + S * pw * ph, dst_base=base, w=pw, w2=w, h2=h)
                for level in range(1, LEVELS):
                    step = float(np.sqrt(sigmas[level] ** 2 - sigmas[level - 1] ** 2))
                    self._blur(pyramid, base + (level - 1) * w * h, pyramid, base + level * w * h, w, h, step)
                self.commands.dispatch(k.detect, "sfm_sift", thread_count=[w, h, 1], pyramid=pyramid,
                                       keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                       counters=b["counters"].storage, base=base, w=w, h=h, octave=index,
                                       threshold=float(o.peak_threshold), edge=float(o.edge_threshold),
                                       capacity=CAPACITY)
            self.commands.dispatch(k.orient, "sfm_sift", thread_count=[CAPACITY, 1, 1], pyramid=pyramid,
                                   keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                   octaves=b["octaves"].storage, oriented=b["oriented"].storage,
                                   counters=b["counters"].storage, histogram=b["histogram"].storage,
                                   capacity=CAPACITY, oriented_capacity=2 * CAPACITY)
        self._wait()
        cut, count = self._cut(b["histogram"].read(np.uint32, HISTOGRAM))
        if not count:
            return Features(np.zeros((0, 6), np.float32), None)
        b["raw"].ensure(32 * count)
        with self.commands.recording("sfm_sift"):
            self.commands.dispatch(k.choose, "sfm_sift", thread_count=[2 * CAPACITY, 1, 1],
                                   keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                   oriented=b["oriented"].storage, counters=b["counters"].storage,
                                   chosen=b["chosen"].storage, placed=b["placed"].storage,
                                   placed_level=b["placed_level"].storage, cut=cut, oriented_capacity=2 * CAPACITY)
            self.commands.dispatch(k.describe, "sfm_sift", thread_count=[count, 1, 1], pyramid=pyramid,
                                   keypoints=b["keypoints"].storage, levels=b["levels"].storage,
                                   octaves=b["octaves"].storage, oriented=b["oriented"].storage,
                                   chosen=b["chosen"].storage, descriptors=b["raw"].storage, count=count)
        self._wait()
        placed = b["placed"].read(np.float32, 4 * count).reshape(count, 4)
        level = b["placed_level"].read(np.uint32, count).astype(np.int64)
        order = np.lexsort((placed[:, 3], placed[:, 0], placed[:, 1], -level))
        if sky is not None:
            order = order[~at_points(sky, placed[order, 0], placed[order, 1], width, height)]
            if not len(order):
                return Features(np.zeros((0, 6), np.float32), None)
        if len(order) > o.hard_max:
            largest = np.argsort(-placed[order, 2], kind="stable")[:o.hard_max]
            order = order[np.sort(largest)]
        n = len(order)
        b["order"].write(order.astype(np.uint32))
        descriptors = self.device.create_buffer(size=128 * n, usage=_USAGE)
        with self.commands.recording("sfm_sift"):
            self.commands.dispatch(k.reorder, "sfm_sift", thread_count=[32 * n, 1, 1], descriptors=b["raw"].storage,
                                   order=b["order"].storage, out=descriptors, count=n)
        x, y, sigma = placed[order, 0], placed[order, 1], placed[order, 2]
        angle = -placed[order, 3]  # Counter-clockwise with y up, as SiftGPU's.
        c, s = sigma * np.cos(angle), sigma * np.sin(angle)
        return Features(np.stack([x, y, c, -s, s, c], 1).astype(np.float32), descriptors)

    def _cut(self, histogram: np.ndarray) -> tuple[int, int]:
        """The finest level kept (levels from the coarsest down until max_features) and the
        oriented keypoints from it up."""
        keys = np.flatnonzero(histogram)[::-1]
        if not len(keys):
            return HISTOGRAM, 0
        total = np.cumsum(histogram[keys])
        last = min(int(np.searchsorted(total, self.options.max_features)), len(keys) - 1)
        return int(keys[last]), int(total[last])

    def _blur(self, src, src_base: int, dst, dst_base: int, w: int, h: int, sigma: float) -> None:
        tmp, middle = self.b["tmp"].storage, self.middle  # The doubled image is in tmp's first half.
        self.commands.dispatch(self.k.blur, "sfm_sift", thread_count=[w, h, 1], src=src, dst=tmp, src_base=src_base,
                               dst_base=middle, w=w, h=h, sigma=sigma, vertical=0)
        self.commands.dispatch(self.k.blur, "sfm_sift", thread_count=[w, h, 1], src=tmp, dst=dst, src_base=middle,
                               dst_base=dst_base, w=w, h=h, sigma=sigma, vertical=1)

    def _wait(self) -> None:
        self.commands.runtime.wait_for_submit(self.commands.last_submit_id)
