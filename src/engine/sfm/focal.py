# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The focal length of cameras whose photos do not record it (video frames, edited photos), from
the matches: a pair's fundamental matrix F gives an essential matrix K^T F K, with two equal
singular values, only at the true focal length. Every pair votes, and the length that most of them
agree on wins. Relative poses found with a wrong guess are wrong, and clips then join crooked."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MIN_MATCHES = 50
MIN_PAIRS = 10
MAX_PAIRS = 500
EPIPOLAR_PX = 1.5
RANGE = 0.3, 5.0     # focal lengths tried, in image widths (the longer side)
SOFT = 0.02          # singular value mismatch beyond which a pair's vote fades
CLEAR = 0.6          # the best must cost less than this share of the typical length's cost,
TELLING = 0.05       # which must be at least this: below it every length fits.
AGREE = 0.85, 1.12   # A less clear best counts when each quarter of the pairs finds the same, to this factor.


def _fundamental(a: np.ndarray, b: np.ndarray, threshold: float) -> np.ndarray | None:
    try:
        F, _ = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, threshold, 0.999, 2000)
    except cv2.error:
        return None
    return F if F is not None and F.shape == (3, 3) and np.isfinite(F).all() else None


def vote(F: np.ndarray) -> float | None:
    """The focal length most of the fundamental matrices (n, 3, 3), of centred points, agree on;
    None when they do not single one out (flat ground seen straight down, too little motion)."""
    def cost(lengths):
        out = []
        for f in lengths:
            K = np.array([f, f, 1.0])
            s = np.linalg.svd(K[:, None] * F * K, compute_uv=False)
            out.append(np.log1p(((s[:, 0] - s[:, 1]) / (s[:, 0] + s[:, 1]) / SOFT) ** 2))
        return np.array(out)  # (lengths, pairs)

    grid = np.geomspace(*RANGE, 120)
    each = cost(grid)
    costs = each.mean(1)
    k = int(np.argmin(costs))
    typical = np.median(costs)
    if k in (0, len(grid) - 1) or typical < TELLING:
        return None
    if costs[k] > CLEAR * typical:
        if len(F) < 4 * MIN_PAIRS or costs[k] > AGREE[0] * typical:
            return None
        quarters = [grid[np.argmin(each[:, q::4].mean(1))] for q in range(4)]
        if max(quarters) > AGREE[1] * min(quarters):
            return None
    fine = np.geomspace(grid[k - 1], grid[k + 1], 41)
    return float(fine[np.argmin(cost(fine).mean(1))])


def estimate(kp: list[np.ndarray], pairs: list, photos: np.ndarray, centre: np.ndarray, width: float) -> float | None:
    """The focal length (px) of the camera that took ``photos`` (a mask), from its matched pairs."""
    own = [p for p in pairs if photos[p[0]] and photos[p[1]] and len(p[2]) >= MIN_MATCHES]
    if len(own) > MAX_PAIRS:
        own = [own[k] for k in np.random.default_rng(0).choice(len(own), MAX_PAIRS, replace=False)]

    def one(pair):
        i, j, m = pair
        return _fundamental((kp[i][m[:, 0]] - centre) / width, (kp[j][m[:, 1]] - centre) / width, EPIPOLAR_PX / width)

    with ThreadPoolExecutor(8) as pool:
        found = [F for F in pool.map(one, own) if F is not None]
    f = vote(np.stack(found)) if len(found) >= MIN_PAIRS else None
    return None if f is None else f * width
