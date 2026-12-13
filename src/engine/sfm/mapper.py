# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Starting poses for Keystone's rounds from the matches alone, as a global mapper does (in the
manner of GLOMAP): relative poses of the verified pairs, rotation averaging, then the positions,
from GPS when the photos have it, else from the feature tracks with the rotations known.

The rounds (``engine.sfm.survey.run_group``) then triangulate, adjust and filter on the GPU, so
this replaces COLMAP's global mapper and the refinement after it. The graph solves here are small
sparse systems (one row per pair or per observation of a few hundred tracks a photo)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, minimum_spanning_tree
from scipy.sparse import identity
from scipy.sparse.linalg import eigsh, spsolve

from engine.sfm import reference as ref

MIN_INLIERS = 30
MAX_ROTATION_ERROR = 5.0  # degrees, pairs disagreeing more with the averaged rotations are dropped
EPIPOLAR_PX = 2.0
TRACKS_PER_PHOTO = 300
THREADS = 8


@dataclass
class Edge:
    i: int
    j: int
    rotation: np.ndarray     # R_j R_i^T
    direction: np.ndarray    # c_i - c_j in camera j, unit
    inliers: int
    matches: np.ndarray      # keypoint pairs that fit the pose


def _normalised(sv, photo: int) -> np.ndarray:
    f, c, _ = ref.full_params("OPENCV", sv.params[sv.cameras[photo]][None, :8])
    return (sv.kp[photo] - c[0]) / f[0]


def relative_poses(sv, photos: np.ndarray, stopped: Callable[[], bool] = lambda: False) -> list[Edge]:
    """The essential matrix of each verified pair (five points, RANSAC) and its pose."""
    member = np.zeros(len(sv.names), bool)
    member[photos] = True
    pairs = [(i, j, m) for i, j, m in sv.pairs if member[i] and member[j] and len(m) >= MIN_INLIERS]
    points = {int(k): _normalised(sv, int(k)) for k in photos}
    focal = sv.params[:, 0]

    def one(pair) -> Edge | None:
        if stopped():
            return None
        i, j, m = pair
        a, b = points[i][m[:, 0]], points[j][m[:, 1]]
        threshold = EPIPOLAR_PX / np.sqrt(focal[sv.cameras[i]] * focal[sv.cameras[j]])
        E, mask = cv2.findEssentialMat(a, b, np.eye(3), cv2.RANSAC, 0.999, threshold, 1000)
        if E is None or E.shape[0] < 3:
            return None
        count, R, t, mask = cv2.recoverPose(E[:3], a, b, np.eye(3), mask=mask)
        if count < MIN_INLIERS:
            return None
        fit = m[mask.reshape(-1) > 0]
        return Edge(i, j, R, t.reshape(3) / max(np.linalg.norm(t), 1e-12), int(count), fit)  # t = R_j (c_i - c_j)

    with ThreadPoolExecutor(THREADS) as pool:
        edges = [e for e in pool.map(one, pairs) if e is not None]
    if stopped():
        raise RuntimeError("stopped")
    return edges


def _log(R: np.ndarray) -> np.ndarray:
    """so(3) vectors of rotations (n, 3, 3)."""
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    theta = np.arccos(cos)
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(theta)
    scale = np.where(s > 1e-7, theta / np.maximum(2 * s, 1e-300), 0.5)
    out = w * scale[:, None]
    near_pi = (s <= 1e-7) & (theta > 1)
    if near_pi.any():  # Axis from the diagonal.
        for k in np.flatnonzero(near_pi):
            d = np.sqrt(np.maximum((np.diag(R[k]) + 1) / 2, 0))
            axis = d * np.sign(np.where(w[k] == 0, 1, w[k]))
            out[k] = np.pi * axis / max(np.linalg.norm(axis), 1e-12)
    return out


def average_rotations(n: int, edges: list[Edge], iterations: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotations of the n photos (spanning tree, then iteratively reweighted
    least squares on the pairs' errors in so(3)) and which photos the pairs reach."""
    ii = np.array([e.i for e in edges])
    jj = np.array([e.j for e in edges])
    Rij = np.stack([e.rotation for e in edges])
    weight = np.array([e.inliers for e in edges], float)
    graph = coo_matrix((-weight, (ii, jj)), shape=(n, n)).tocsr()
    tree = minimum_spanning_tree(graph)
    tree = (tree + tree.T).tocsr()
    root = int(np.argmax(np.bincount(np.r_[ii, jj], minlength=n)))
    order, parent = breadth_first_order(tree, root, directed=False)
    reached = np.zeros(n, bool)
    reached[order] = True
    R = np.tile(np.eye(3), (n, 1, 1))
    lookup = {(e.i, e.j): e.rotation for e in edges}
    for k in order[1:]:
        p = parent[k]
        R[k] = lookup[(p, k)] @ R[p] if (p, k) in lookup else lookup[(k, p)].T @ R[p]
    use = reached[ii] & reached[jj]
    index = np.full(n, -1)
    free = reached.copy()
    free[root] = False
    index[free] = np.arange(free.sum())
    for _ in range(iterations):
        r = _log(np.einsum("nab,ncb,ndc->nad", R[jj], R[ii], Rij))  # R_j R_i^T R_ij^T
        angle = np.linalg.norm(r, axis=1)
        w = weight / np.sqrt(angle ** 2 + np.radians(0.5) ** 2) * use  # L1-like IRLS
        rhs = -np.einsum("nba,nb->na", R[jj], r)                         # d_j - d_i = -R_j^T r
        rows, cols, vals = [], [], []
        b = np.zeros(3 * free.sum())
        for a, sign in ((ii, -1.0), (jj, 1.0)):
            for c, other in ((ii, -1.0), (jj, 1.0)):
                ok = (index[a] >= 0) & (index[c] >= 0) & (w > 0)
                for d in range(3):
                    rows.append(3 * index[a[ok]] + d)
                    cols.append(3 * index[c[ok]] + d)
                    vals.append(sign * other * w[ok])
            ok = (index[a] >= 0) & (w > 0)
            np.add.at(b, (3 * index[a[ok]][:, None] + np.arange(3)).reshape(-1), (sign * w[ok, None] * rhs[ok]).reshape(-1))
        A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(b), len(b)))
        delta = np.zeros((n, 3))
        delta[free] = spsolve((A + 1e-12 * identity(len(b))).tocsc(), b).reshape(-1, 3)
        R = np.einsum("nab,nbc->nac", R, ref.so3_exp(delta))
        if np.abs(delta).max() < 1e-7:
            break
    r = _log(np.einsum("nab,ncb,ndc->nad", R[jj], R[ii], Rij))
    good = np.degrees(np.linalg.norm(r, axis=1)) <= MAX_ROTATION_ERROR
    return R, reached, use & good


def align_to_gps(R: np.ndarray, edges: list[Edge], kept: np.ndarray, gps: np.ndarray) -> np.ndarray:
    """The averaged rotations turned into the GPS frame: the world rotation that best takes the
    pairs' baseline directions to the GPS ones (long baselines only)."""
    ii = np.array([e.i for e in edges])[kept]
    jj = np.array([e.j for e in edges])[kept]
    d = np.einsum("nba,nb->na", R[jj], np.stack([e.direction for e in edges])[kept])
    g = gps[ii] - gps[jj]
    length = np.linalg.norm(g, axis=1)
    w = (length > np.percentile(length, 25)).astype(float)
    g = g / np.maximum(length, 1e-9)[:, None]
    for _ in range(4):
        u, _, vt = np.linalg.svd((g * w[:, None]).T @ d)
        G = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
        err = np.degrees(np.arccos(np.clip(np.einsum("na,na->n", d @ G.T, g), -1, 1)))
        w = w * (err < max(10.0, 3 * np.median(err[w > 0])))
    return np.einsum("nab,cb->nac", R, G)  # R_k G^T


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def pose_tracks(sv, edges: list[Edge], kept: np.ndarray) -> np.ndarray:
    """Track of every keypoint (-1 for none) from the matches that fit the kept pairs' poses;
    tracks through one photo twice are dropped."""
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    pairs = [e for e, k in zip(edges, kept) if k]
    a = np.concatenate([e.matches[:, 0] + offset[e.i] for e in pairs])
    b = np.concatenate([e.matches[:, 1] + offset[e.j] for e in pairs])
    total = int(offset[-1])
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(total, total)), directed=False)
    linked = np.zeros(total, bool)
    linked[a] = linked[b] = True
    photo = np.searchsorted(offset, np.arange(total), side="right") - 1
    label[~linked] = -1
    seen = np.unique(np.stack([label[linked], photo[linked]], 1), axis=0)
    twice = np.bincount(seen[:, 0], minlength=label.max() + 1) != np.bincount(label[linked], minlength=label.max() + 1)
    label[linked & twice[np.maximum(label, 0)]] = -1
    return label


def positions_from_tracks(sv, photos: np.ndarray, R: np.ndarray, tracks: np.ndarray,
                          iterations: int = 3) -> np.ndarray:
    """Camera centres with the rotations known, by LiGT (Cai et al. 2021): on each of ``tracks``
    the two views of widest parallax give the point's depth linearly in their centres, and every
    other view's ray must pass through that point. The centres (first photo at the origin) are
    the smallest eigenvector of the resulting quadratic form; views whose rays then miss by more
    than a few degrees are dropped and it is solved again."""
    where = np.full(len(sv.names), -1)
    where[photos] = np.arange(len(photos))
    offset = np.cumsum([0] + [len(k) for k in sv.kp])
    length = np.bincount(tracks[tracks >= 0])
    dice = np.random.default_rng(0).random(len(length))
    obs_photo, obs_track, rays = [], [], []
    for p in photos:
        t = tracks[offset[p]:offset[p + 1]]
        pick = np.flatnonzero((t >= 0) & (length[np.maximum(t, 0)] >= 3))
        if len(pick) > TRACKS_PER_PHOTO:
            pick = pick[np.argsort(dice[t[pick]])[:TRACKS_PER_PHOTO]]
        u = np.column_stack([_normalised(sv, int(p))[pick], np.ones(len(pick))]) @ R[p]  # R^T m, in rows
        obs_photo.append(np.full(len(pick), where[p]))
        obs_track.append(t[pick])
        rays.append(u / np.linalg.norm(u, axis=1, keepdims=True))
    return ligt(np.concatenate(obs_photo), np.concatenate(obs_track), np.concatenate(rays), len(photos), iterations)


def ligt(obs_photo: np.ndarray, obs_track: np.ndarray, rays: np.ndarray, n: int, iterations: int = 3) -> np.ndarray:
    """Centres of n cameras from unit world rays (photo, track) by LiGT; see positions_from_tracks."""
    use = np.ones(len(rays), bool)
    centres = np.zeros((n, 3))
    for _ in range(iterations):
        keep = use & (np.bincount(obs_track[use], minlength=obs_track.max() + 1)[obs_track] >= 3)
        o_photo, o_track, o_rays = obs_photo[keep], obs_track[keep], rays[keep]
        order = np.argsort(o_track, kind="stable")
        o_photo, o_track, o_rays = o_photo[order], o_track[order], o_rays[order]
        starts = np.flatnonzero(np.r_[True, o_track[1:] != o_track[:-1]])
        lengths = np.diff(np.r_[starts, len(o_track)])
        rows, cols, vals = [], [], []
        base_of = np.zeros((0, 2), int)
        for L in np.unique(lengths):
            idx = starts[lengths == L][:, None] + np.arange(L)              # (T, L)
            u = o_rays[idx]
            cross = np.linalg.norm(np.cross(u[:, :, None], u[:, None, :]), axis=-1)
            flat = cross.reshape(len(idx), -1).argmax(1)
            l, r = np.divmod(flat, L)
            T = np.arange(len(idx))
            ul, ur = u[T, l], u[T, r]
            w = np.cross(ur, ul)
            theta2 = (w * w).sum(1)
            a = np.cross(ur, w)                                             # theta2 d_l = a . (c_l - c_r)
            others = np.ones((len(idx), L), bool)
            others[T, l] = others[T, r] = False
            ti, k = np.nonzero(others)
            ui = _skew(u[ti, k])
            Bl = ui @ (theta2[ti, None, None] * np.eye(3) + ul[ti, :, None] * a[ti, None, :])
            Br = -ui @ (ul[ti, :, None] * a[ti, None, :])
            Bi = -theta2[ti, None, None] * ui
            J = np.concatenate([Bl, Bi, Br], 2) / theta2[ti, None, None]    # (K, 3, 9) on c_l, c_i, c_r
            cams = np.stack([o_photo[idx[ti, l[ti]]], o_photo[idx[ti, k]], o_photo[idx[ti, r[ti]]]], 1)
            JtJ = np.einsum("kai,kaj->kij", J, J)                           # (K, 9, 9)
            index = (3 * cams[:, :, None] + np.arange(3)).reshape(-1, 9)
            rows.append(np.broadcast_to(index[:, :, None], JtJ.shape).reshape(-1))
            cols.append(np.broadcast_to(index[:, None, :], JtJ.shape).reshape(-1))
            vals.append(JtJ.reshape(-1))
            base_of = np.vstack([base_of, np.stack([idx[T, l], idx[T, r]], 1)])
        M = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * n, 3 * n))
        sub = M[3:, 3:]
        sub = sub / abs(sub.diagonal()).mean()
        if sub.shape[0] <= 3000:
            vec = np.linalg.eigh(sub.toarray())[1][:, :1]
        else:
            vec = eigsh(sub.tocsc(), k=1, sigma=0, which="LM")[1]
        centres = np.vstack([np.zeros(3), vec[:, 0].reshape(-1, 3)])
        # Each track's point from its base pair, then every ray's angle to it.
        bl, br = base_of[:, 0], base_of[:, 1]
        cl, cr = centres[o_photo[bl]], centres[o_photo[br]]
        ul, ur = o_rays[bl], o_rays[br]
        w = np.cross(ur, ul)
        depth = np.einsum("na,na->n", np.cross(ur, w), cl - cr) / np.maximum((w * w).sum(1), 1e-300)
        if np.median(depth) < 0:
            centres, depth = -centres, -depth
            cl = -cl
        X = cl + depth[:, None] * ul
        point = np.zeros((o_track.max() + 1, 3))
        point[o_track[bl]] = X
        v = point[o_track] - centres[o_photo]
        angle = np.arccos(np.clip(np.einsum("na,na->n", v, o_rays) / np.maximum(np.linalg.norm(v, axis=1), 1e-300), -1, 1))
        bad = np.zeros(len(rays), bool)
        bad[np.flatnonzero(keep)[order]] = angle > max(np.radians(3.0), 3 * np.median(angle))
        use &= ~bad
    spread = np.median(np.linalg.norm(centres - np.median(centres, 0), axis=1))
    return centres / max(spread, 1e-12)


def start(sv, gps: np.ndarray | None = None, say: Callable[[str], None] = print,
          stopped: Callable[[], bool] = lambda: False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rotations, centres, registered) of every photo of ``sv``; the centres are the GPS ones
    when given, else in an arbitrary frame and scale."""
    n = len(sv.names)
    rot, pos, registered = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3)), np.zeros(n, bool)
    for photos in sv.groups:
        edges = relative_poses(sv, photos, stopped)
        if len(edges) < len(photos) - 1:
            say(f"{len(edges)} pairs give a relative pose for {len(photos)} photos")
        if not edges:
            continue
        R, reached, kept = average_rotations(n, edges)
        group = np.asarray(photos)[reached[photos]]
        _, label = connected_components(coo_matrix(
            (np.ones(int(kept.sum())), (np.array([e.i for e in edges])[kept], np.array([e.j for e in edges])[kept])),
            shape=(n, n)), directed=False)
        sizes = np.bincount(label[group])
        group = group[label[group] == np.argmax(sizes)]
        if len(group) < 3:
            continue
        say(f"rotations of {len(group):,} photos from {int(kept.sum()):,} pairs")
        if gps is not None:
            rot[group] = align_to_gps(R, edges, kept, gps)[group]
            pos[group] = gps[group]
        else:
            rot[group] = R[group]
            pos[group] = positions_from_tracks(sv, group, R, pose_tracks(sv, edges, kept))
        registered[group] = True
    return rot, pos, registered
