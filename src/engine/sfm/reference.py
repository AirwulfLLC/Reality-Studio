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


def inverse3(m: np.ndarray) -> np.ndarray:
    """Inverses of (n, 3, 3) matrices by the adjugate, as Keystone's."""
    a, b, c = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    d, e, f = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    g, h, i = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    co = np.stack((e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f,
                   d * h - e * g, b * g - a * h, a * e - b * d), -1).reshape(-1, 3, 3)
    det = a * co[:, 0, 0] + b * co[:, 1, 0] + c * co[:, 2, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return co / det[:, None, None]


def lm_diagonal(diag: np.ndarray) -> np.ndarray:
    """Ceres' LM diagonal with Jacobi scaling, in unscaled parameters."""
    scale = 1 + np.sqrt(diag)
    return np.clip(diag / scale ** 2, 1e-6, 1e32) * scale ** 2


class Problem:
    """Keystone's bundle adjustment problem (keystone_sfm.gpu.bundle) in float64 numpy, with
    observations sorted by point."""

    def __init__(self, model, params, image_camera, obs_image, obs_point, obs_xy, free_params,
                 constant_pose, fixed_translation=(), constant_camera=None):
        self.model = model
        self.image_camera = np.asarray(image_camera)
        self.obs_image, self.obs_point = np.asarray(obs_image), np.asarray(obs_point)
        self.obs_xy = np.asarray(obs_xy, dtype=np.float64)
        self.free = np.asarray(free_params, dtype=np.int64)
        num_images, num_cameras = len(self.image_camera), len(params)
        self.num_points = int(self.obs_point.max()) + 1 if len(self.obs_point) else 0
        used = np.zeros(num_images, bool)
        used[self.obs_image] = True
        pose_free = np.repeat((used & ~np.asarray(constant_pose, bool))[:, None], 6, 1)
        for image, dimension in fixed_translation:
            pose_free[image, 3 + dimension] = False
        cams = np.zeros(num_cameras, bool)
        cams[self.image_camera[self.obs_image]] = True
        if constant_camera is not None:
            cams &= ~np.asarray(constant_camera, bool)
        camera_free = np.repeat(cams[:, None], len(self.free), 1)
        flags = np.concatenate([pose_free.ravel(), camera_free.ravel()])
        index = np.cumsum(flags) - 1
        self.size = int(flags.sum())
        index[~flags] = self.size
        self.pose_index = index[:pose_free.size].reshape(-1, 6)
        self.camera_index = index[pose_free.size:].reshape(camera_free.shape)
        self.obs_index = np.concatenate([self.pose_index[self.obs_image],
                                         self.camera_index[self.image_camera[self.obs_image]]], 1)

    def plus(self, values, delta_y, delta_x):
        rotations, translations, params, points = values
        padded = np.append(delta_y, 0.0)
        pose = padded[self.pose_index]
        params = params.copy()
        params[:, self.free] += padded[self.camera_index]
        return so3_exp(pose[:, :3]) @ rotations, translations + pose[:, 3:], params, points + delta_x

    def evaluate(self, values, jacobians=False):
        rotations, translations, params, points = values
        out = residuals(self.model, params, rotations, translations, points, self.image_camera, self.obs_image,
                        self.obs_point, self.obs_xy, jacobians)
        squared = (out[0] ** 2).sum(-1)
        cost = float((np.sqrt(1 + squared) - 1).sum())
        if not jacobians:
            return cost
        weight = (1 + squared) ** -0.25
        j_camera = np.concatenate([out[2][:, :, :6], out[2][:, :, 6 + self.free]], 2) * weight[:, None, None]
        return cost, out[0] * weight[:, None], j_camera, out[3] * weight[:, None, None]

    def normal_equations(self, res, j_camera, j_point):
        n = self.size + 1
        jt = j_camera.transpose(0, 2, 1)
        g_y = np.zeros(n)
        np.add.at(g_y, self.obs_index.ravel(), (jt @ res[:, :, None])[:, :, 0].ravel())
        g_x = np.zeros((self.num_points, 3))
        np.add.at(g_x, self.obs_point, (j_point.transpose(0, 2, 1) @ res[:, :, None])[:, :, 0])
        v = np.zeros((self.num_points, 3, 3))
        np.add.at(v, self.obs_point, j_point.transpose(0, 2, 1) @ j_point)
        u_blocks = jt @ j_camera
        diag_y = np.zeros(n)
        np.add.at(diag_y, self.obs_index.ravel(), np.diagonal(u_blocks, axis1=1, axis2=2).ravel())
        return dict(g_y=g_y[:-1], g_x=g_x, v=v, w=jt @ j_point, u_blocks=u_blocks, diag_y=diag_y[:-1],
                    diag_x=np.diagonal(v, axis1=1, axis2=2).copy())

    def schur(self, system, radius):
        """The damped reduced camera system (S, rhs, V^-1)."""
        n = self.size + 1
        damp_y = lm_diagonal(system["diag_y"]) / radius
        v = system["v"] + np.einsum("pi,ij->pij", lm_diagonal(system["diag_x"]) / radius, np.eye(3))
        observed = np.bincount(self.obs_point, minlength=self.num_points) > 0
        v[~observed] = np.eye(3)
        v_inv = inverse3(v)
        v_inv[~observed] = 0
        w = system["w"]
        wv = w @ v_inv[self.obs_point]
        s = np.zeros((n, n))
        rows = self.obs_index
        np.add.at(s, (rows[:, :, None], rows[:, None, :]), system["u_blocks"])
        ptr = np.searchsorted(self.obs_point, np.arange(self.num_points + 1))
        lengths = np.diff(ptr)
        for length in np.unique(lengths):
            starts = ptr[:-1][lengths == length]
            obs = starts[:, None] + np.arange(length)
            blocks = np.einsum("pakx,pbjx->pabkj", wv[obs], w[obs])
            ra, rb = rows[obs][:, :, None, :, None], rows[obs][:, None, :, None, :]
            np.add.at(s, (np.broadcast_to(ra, blocks.shape), np.broadcast_to(rb, blocks.shape)), -blocks)
        s = s[:-1, :-1] + np.diag(damp_y)
        g_x = system["g_x"]
        scatter = np.zeros(n)
        np.add.at(scatter, rows.ravel(), (wv @ g_x[self.obs_point][:, :, None])[:, :, 0].ravel())
        return s, -system["g_y"] + scatter[:-1], v_inv

    def back_substitute(self, system, v_inv, delta_y):
        padded = np.append(delta_y, 0.0)
        wt_dy = (system["w"].transpose(0, 2, 1) @ padded[self.obs_index][:, :, None])[:, :, 0]
        total = np.zeros_like(system["g_x"])
        np.add.at(total, self.obs_point, wt_dy)
        return (v_inv @ (-system["g_x"] - total)[:, :, None])[:, :, 0]


def bundle_adjust(model, params, image_camera, rotations, translations, points, obs_image, obs_point, obs_xy,
                  free_params, constant_pose, fixed_translation=(), constant_camera=None, max_iterations=100,
                  function_tolerance=1e-6, gradient_tolerance=1e-4):
    """keystone_sfm.gpu.bundle.bundle_adjust with its dense direct solve. Returns the adjusted
    (rotations, translations, params, points) and a summary."""
    problem = Problem(model, params, image_camera, obs_image, obs_point, obs_xy, free_params, constant_pose,
                      fixed_translation, constant_camera)
    values = (np.asarray(rotations, float), np.asarray(translations, float), np.asarray(params, float),
              np.asarray(points, float))
    cost, res, j_camera, j_point = problem.evaluate(values, True)
    initial = cost
    system = problem.normal_equations(res, j_camera, j_point)
    radius, decrease = 1e4, 2.0
    invalid = iteration = 0
    history = []

    def converged(system):
        return max(np.abs(system["g_y"]).max() if problem.size else 0.0, np.abs(system["g_x"]).max()) \
            <= gradient_tolerance

    if converged(system):
        return values, dict(iterations=0, initial_cost=initial, final_cost=initial)
    while iteration < max_iterations:
        iteration += 1
        with np.errstate(invalid="ignore", over="ignore"):
            s, rhs, v_inv = problem.schur(system, radius)
        delta_y = None
        if np.isfinite(v_inv).all():
            try:
                factor = np.linalg.cholesky(s)
                delta_y = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
            except np.linalg.LinAlgError:
                pass
        if delta_y is None or not np.isfinite(delta_y).all():
            invalid += 1
            radius /= decrease
            decrease *= 2
            if invalid >= 10 or radius < 1e-32:
                break
            continue
        invalid = 0
        delta_x = problem.back_substitute(system, v_inv, delta_y)
        padded = np.append(delta_y, 0.0)
        j_delta = (j_camera @ padded[problem.obs_index][:, :, None])[:, :, 0] \
            + (j_point @ delta_x[problem.obs_point][:, :, None])[:, :, 0]
        model_change = -float((res * j_delta).sum() + 0.5 * (j_delta * j_delta).sum())
        candidate = problem.plus(values, delta_y, delta_x)
        evaluated = problem.evaluate(candidate, True)
        new_cost = evaluated[0]
        if not np.isfinite(new_cost):
            radius /= decrease
            decrease *= 2
            continue
        if abs(cost - new_cost) <= function_tolerance * cost:
            break
        quality = (cost - new_cost) / model_change if model_change > 0 else -1.0
        history.append((cost, new_cost, model_change, radius))
        if quality > 1e-3:
            values = candidate
            radius = min(radius / max(1 / 3, 1 - (2 * quality - 1) ** 3), 1e16)
            decrease = 2.0
            cost, res, j_camera, j_point = evaluated
            system = problem.normal_equations(res, j_camera, j_point)
            if converged(system):
                break
        else:
            radius /= decrease
            decrease *= 2
            if radius < 1e-32:
                break
    return values, dict(iterations=iteration, initial_cost=initial, final_cost=cost, history=history)
