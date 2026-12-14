# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Pairs of photos that look alike, for photos without GPS: their sequence only pairs neighbours,
so separate clips (or far parts of one) showing the same place are never matched. Each photo's
SIFT descriptors are summed into a VLAD signature (residuals to WORDS visual words, a codebook
learned from the photos themselves); each photo is then paired with its NEAREST most alike."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from engine.sfm.database import Database

WORDS = 64
SAMPLE = 100  # descriptors of each photo the codebook learns from
NEAREST = 10


def codebook(sample: np.ndarray, words: int = WORDS, rounds: int = 10, seed: int = 0) -> np.ndarray:
    """``words`` centres of the rows of ``sample`` by k-means."""
    rng = np.random.default_rng(seed)
    centres = sample[rng.choice(len(sample), min(words, len(sample)), replace=False)].copy()
    for _ in range(rounds):
        word = _nearest(sample, centres)
        for k in range(len(centres)):
            mine = sample[word == k]
            if len(mine):
                centres[k] = mine.mean(0)
    return centres


def _nearest(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return (x @ centres.T - 0.5 * (centres * centres).sum(1)).argmax(1)


def signature(descriptors: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The VLAD of a photo: per word the sum of its descriptors' residuals, each word's part
    and then the whole (after a square root of each value) of unit length."""
    v = np.zeros_like(centres)
    if len(descriptors):
        x = descriptors.astype(np.float32)
        word = _nearest(x, centres)
        np.add.at(v, word, x - centres[word])
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    v = np.sign(v) * np.sqrt(np.abs(v))
    v = v.reshape(-1)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def alike(descriptors: list[np.ndarray], nearest: int = NEAREST, seed: int = 0) -> set[tuple[int, int]]:
    """(i, j), i < j: each photo with the ``nearest`` others most alike."""
    rng = np.random.default_rng(seed)
    sample = np.concatenate([d[rng.choice(len(d), min(SAMPLE, len(d)), replace=False)] for d in descriptors
                             if len(d)]).astype(np.float32)
    centres = codebook(sample, seed=seed)
    sig = np.stack([signature(d, centres) for d in descriptors])
    score = sig @ sig.T
    np.fill_diagonal(score, -np.inf)
    best = np.argsort(-score, axis=1)[:, :nearest]
    return {(min(i, int(j)), max(i, int(j))) for i, row in enumerate(best) for j in row}


def similar_pairs(database: Path, names: list[str], nearest: int = NEAREST) -> set[tuple[str, str]]:
    """Name pairs (a < b) of the photos most alike, from their descriptors in the database."""
    with Database(database) as db:
        ids = db.image_ids()
        found = [n for n in names if n in ids]
        descriptors = [np.asarray(db.read_features(ids[n])[1]) for n in found]
    if len(found) < 3:
        return set()
    return {tuple(sorted((found[i], found[j]))) for i, j in alike(descriptors, nearest)}
