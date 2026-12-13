"""Float64 numpy reference of ``shaders/sfm/camera.slang``: COLMAP's camera models as Keystone
projects them, with the Jacobians of the reprojection residual."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    id: int
    num_focal: int
    num_extra: int

    @property
    def num_params(self) -> int:
        return self.num_focal + 2 + self.num_extra


MODELS = {
    "SIMPLE_PINHOLE": Model(0, 1, 0),
    "PINHOLE": Model(1, 2, 0),
    "SIMPLE_RADIAL": Model(2, 1, 1),
    "RADIAL": Model(3, 1, 2),
    "OPENCV": Model(4, 2, 4),
    "FULL_OPENCV": Model(6, 2, 8),
}


def model_info(name: str) -> Model:
    if name not in MODELS:
        raise ValueError(f"unsupported camera model {name!r}; choose from {', '.join(MODELS)}")
    return MODELS[name]


def full_params(name: str, params: np.ndarray):
    """(f (n, 2), c (n, 2), k (n, 8)) in FULL_OPENCV order of ``params`` (n, P)."""
    info = model_info(name)
    params = np.asarray(params, dtype=np.float64)
    nf = info.num_focal
    f = np.repeat(params[:, :1], 2, 1) if nf == 1 else params[:, :2]
    k = np.zeros((len(params), 8))
    k[:, :info.num_extra] = params[:, nf + 2:]
    return f, params[:, nf:nf + 2], k


def distort(k: np.ndarray, ab: np.ndarray):
    """m (n, 2), dm/d(a, b) (n, 2, 2), dm/dk (n, 2, 8)."""
    a, b = ab[:, 0], ab[:, 1]
    k1, k2, p1, p2, k3, k4, k5, k6 = k.T
    r2 = a * a + b * b
    num = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    den = 1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3
    radial = num / den
    g = ((k1 + 2 * k2 * r2 + 3 * k3 * r2 ** 2) - radial * (k4 + 2 * k5 * r2 + 3 * k6 * r2 ** 2)) / den
    m = np.stack([a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a),
                  b * radial + 2 * p2 * a * b + p1 * (r2 + 2 * b * b)], -1)
    cross = 2 * g * a * b + 2 * p1 * a + 2 * p2 * b
    dm = np.stack([radial + 2 * g * a * a + 2 * p1 * b + 6 * p2 * a, cross,
                   cross, radial + 2 * g * b * b + 2 * p2 * a + 6 * p1 * b], -1).reshape(-1, 2, 2)
    v, w = ab / den[:, None], -ab * (radial / den)[:, None]
    dk = np.stack([v * r2[:, None], v * r2[:, None] ** 2, np.stack([2 * a * b, r2 + 2 * b * b], -1),
                   np.stack([r2 + 2 * a * a, 2 * a * b], -1), v * r2[:, None] ** 3,
                   w * r2[:, None], w * r2[:, None] ** 2, w * r2[:, None] ** 3], -1)
    return m, dm, dk


def project(name: str, params: np.ndarray, points: np.ndarray, eps: float = np.finfo(np.float64).eps):
    """Pixels (n, 2), valid (n,), d pixel / d point (n, 2, 3), d pixel / d params (n, 2, P) of
    camera-frame ``points`` (n, 3) with per-point ``params`` (n, P); Jacobians zero where invalid."""
    info = model_info(name)
    f, c, k = full_params(name, params)
    points = np.asarray(points, dtype=np.float64)
    valid = points[:, 2] > eps
    q = np.where(valid[:, None], points, [0.0, 0.0, 1.0])
    iz = 1 / q[:, 2]
    ab = q[:, :2] * iz[:, None]
    m, dm, dk = distort(k, ab)
    pixels = f * m + c
    jm = f[:, :, None] * dm * iz[:, None, None]
    d_point = np.concatenate([jm, -(jm @ ab[:, :, None])], 2)
    n, nf = len(points), info.num_focal
    d_params = np.zeros((n, 2, info.num_params))
    if nf == 1:
        d_params[:, :, 0] = m
    else:
        d_params[:, 0, 0], d_params[:, 1, 1] = m[:, 0], m[:, 1]
    d_params[:, 0, nf], d_params[:, 1, nf + 1] = 1, 1
    d_params[:, :, nf + 2:] = f[:, :, None] * dk[:, :, :info.num_extra]
    mask = valid[:, None, None]
    return pixels, valid, d_point * mask, d_params * mask


def skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], -1).reshape(-1, 3, 3)


def residuals(name, params, rotations, translations, points, image_camera, obs_image, obs_point, obs_xy,
              jacobians=False):
    """Keystone's reprojection residuals (projected - observed, zero where invalid) of
    cam_from_world poses (R, t), and with ``jacobians`` d residual / (w, t, params) (O, 2, 6 + P)
    for the left update exp(w) R, and d residual / point (O, 2, 3)."""
    r = rotations[obs_image]
    rotated = np.einsum("nij,nj->ni", r, points[obs_point])
    camera = rotated + translations[obs_image]
    pixels, valid, d_point, d_params = project(name, params[image_camera[obs_image]], camera)
    res = np.where(valid[:, None], pixels - obs_xy, 0.0)
    if not jacobians:
        return res, valid
    j_camera = np.concatenate([d_point @ -skew(rotated), d_point, d_params], 2)
    return res, valid, j_camera, d_point @ r


def so3_exp(w: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(w, axis=-1)[:, None, None]
    k = skew(w)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1 - theta ** 2 / 6, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta ** 2 / 24, (1 - np.cos(safe)) / safe ** 2)
    return np.eye(3) + a * k + b * k @ k


def undistort(name: str, params: np.ndarray, pixels: np.ndarray):
    """Normalized coordinates (n, 2) of ``pixels`` and whether the Newton iteration converged."""
    f, c, k = full_params(name, params)
    m0 = (np.asarray(pixels, dtype=np.float64) - c) / f
    x = m0.copy()
    done = np.zeros(len(x), dtype=bool)
    for _ in range(100):
        m, dm, _ = distort(k, x)
        step = np.linalg.solve(dm, (m - m0)[:, :, None])[:, :, 0]
        radius2 = np.maximum((x * x).sum(-1) * 0.01, 0.01)
        norm2 = (step * step).sum(-1)
        step *= np.where(norm2 > radius2, np.sqrt(radius2 / np.maximum(norm2, 1e-300)), 1.0)[:, None]
        step[done | ~np.isfinite(step).all(-1)] = 0
        x -= step
        done |= (step * step).sum(-1) < 1e-10
        if done.all():
            break
    return x, done
