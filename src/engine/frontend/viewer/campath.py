"""Camera paths: a spline through keyframes, its playback, and its handles in the 3D view.

Positions follow cubic Bezier segments; rotation and field of view are blended along the way in
yaw, pitch and roll about the vertical, so that the horizon stays level between level keyframes.
GPU-free; the viewer, the timeline and the video export all sample :meth:`CameraPath.pose`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np

from engine.frontend.project import SavedView
from engine.frontend.viewer.measure import plane_basis
from engine.frontend.viewer.tools import _line_param, _ray_plane, view_matrix

SAMPLES = 48  # Points per segment of the arc-length table.
KEY, OUT, IN, AIM, TARGET = "key", "out", "in", "aim", "target"
MAX_UNDO = 50
KEY_FIRST_PX = 5.0  # A keyframe is grabbed before its ring or handles this much nearer the cursor.


def _vec(v) -> np.ndarray:
    return np.array([float(x) for x in v], dtype=np.float64)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-300)


def angles_of(forward, down, up) -> tuple[float, float, float]:
    """Yaw, pitch and roll (radians) of a camera about ``up``; steady through straight down."""
    a, b = plane_basis(up)
    up = _unit(up)
    f = _unit(forward)
    r = _unit(np.cross(np.asarray(down, dtype=np.float64), f))
    yaw = math.atan2(float(r @ b), float(r @ a))
    roll = math.asin(float(np.clip(r @ up, -1.0, 1.0)))
    ahead = np.cross(up, math.cos(yaw) * a + math.sin(yaw) * b)
    return yaw, math.atan2(float(f @ np.cross(r, ahead)), float(f @ ahead)), roll


def axes_of(yaw: float, pitch: float, roll: float, up) -> tuple[np.ndarray, np.ndarray]:
    """(forward, down) of :func:`angles_of`'s angles."""
    a, b = plane_basis(up)
    up = _unit(up)
    level = math.cos(yaw) * a + math.sin(yaw) * b
    ahead = np.cross(up, level)
    r = math.cos(roll) * level + math.sin(roll) * up
    f = math.cos(pitch) * ahead + math.sin(pitch) * np.cross(r, ahead)
    return f, np.cross(f, r)


def tilt_of(forward, down, up) -> float:
    """How far the horizon is turned (radians), seen along ``forward``."""
    f, down = _unit(forward), np.asarray(down, dtype=np.float64)
    level = np.cross(f, _unit(up))
    if np.linalg.norm(level) < 1e-6:
        return 0.0
    level = _unit(level)
    return math.atan2(float(down @ level), float(down @ np.cross(f, level)))


def tilted(forward, up, tilt: float) -> np.ndarray | None:
    """The screen-down axis of a camera looking along ``forward`` with that tilt."""
    f = _unit(forward)
    level = np.cross(f, _unit(up))
    if np.linalg.norm(level) < 1e-6:
        return None
    level = _unit(level)
    return math.cos(tilt) * np.cross(f, level) + math.sin(tilt) * level


@dataclass
class PathKey:
    """A keyframe. ``seconds`` is the time to the next one; ``out`` and ``into`` are the curve's
    handles relative to ``eye`` (None: smooth, worked out from the neighbours)."""

    eye: np.ndarray
    forward: np.ndarray
    up: np.ndarray  # The camera's +y, screen-down, as in SavedView.
    fovy: float = 45.0
    pivot_dist: float = 1.0
    seconds: float = 3.0
    out: np.ndarray | None = None
    into: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.eye, self.forward, self.up = _vec(self.eye), _unit(_vec(self.forward)), _unit(_vec(self.up))

    @classmethod
    def of(cls, view, seconds: float = 3.0) -> PathKey:
        return cls(view.eye, view.forward, view.up, float(view.fovy), float(view.pivot_dist), seconds)

    def to_json(self) -> dict:
        d = {"eye": self.eye.tolist(), "forward": self.forward.tolist(), "up": self.up.tolist(),
             "fovy": self.fovy, "pivot_dist": self.pivot_dist, "seconds": self.seconds}
        if self.out is not None:
            d["out"], d["into"] = self.out.tolist(), self.into.tolist()
        return d

    @classmethod
    def from_json(cls, d: dict) -> PathKey:
        key = cls(d["eye"], d["forward"], d["up"], float(d.get("fovy", 45.0)),
                  float(d.get("pivot_dist", 1.0)), max(0.05, float(d.get("seconds", 3.0))))
        if d.get("out") and d.get("into"):
            key.out, key.into = _vec(d["out"]), _vec(d["into"])
        return key


@dataclass
class CameraPath:
    keys: list[PathKey] = field(default_factory=list)
    closed: bool = False
    constant: bool = True  # One speed all along, instead of each keyframe's own seconds.
    ease: float = 1.0  # Seconds to speed up at the start and slow down at the end.
    target: np.ndarray | None = None  # A point to keep looking at, instead of the keys' rotation.

    def to_json(self) -> dict:
        return {"keys": [k.to_json() for k in self.keys], "closed": self.closed,
                "constant": self.constant, "ease": self.ease,
                "target": None if self.target is None else [float(v) for v in self.target]}

    @classmethod
    def from_json(cls, data: dict | None) -> CameraPath:
        d = data or {}
        return cls([PathKey.from_json(k) for k in d.get("keys") or []], bool(d.get("closed", False)),
                   bool(d.get("constant", True)), float(d.get("ease", 1.0)),
                   _vec(d["target"]) if d.get("target") else None)

    @property
    def looped(self) -> bool:
        return self.closed and len(self.keys) >= 3

    @property
    def segments(self) -> int:
        n = len(self.keys)
        return 0 if n < 2 else n if self.looped else n - 1

    @property
    def duration(self) -> float:
        return float(sum(k.seconds for k in self.keys[:self.segments]))

    def set_duration(self, seconds: float) -> None:
        total = self.duration
        if total > 0:
            for k in self.keys[:self.segments]:
                k.seconds *= max(seconds, 0.1) / total

    def handles(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each key's (out, into) handle, relative to it."""
        keys, n = self.keys, len(self.keys)
        found: list = [None if k.out is None else (k.out, k.into) for k in keys]
        ends = []
        for i, k in enumerate(keys):
            if found[i] is not None:
                continue
            if not self.looped and i in (0, n - 1):
                ends.append(i)
                continue
            before, after = k.eye - keys[i - 1].eye, keys[(i + 1) % n].eye - k.eye
            l0, l1 = float(np.linalg.norm(before)), float(np.linalg.norm(after))
            if l0 < 1e-12 or l1 < 1e-12:
                found[i] = (np.zeros(3), np.zeros(3))
                continue
            d = (before / l0 * l1 + after / l1 * l0) / (l0 + l1)
            d /= max(float(np.linalg.norm(d)), 0.7)  # Sharp turns get shorter handles.
            found[i] = (d * l1 / 3.0, -d * l0 / 3.0)
        for i in ends:
            if n < 2:
                found[i] = (np.zeros(3), np.zeros(3))
                continue
            j, side = (1, 1) if i == 0 else (n - 2, 0)
            aim = keys[j].eye - keys[i].eye
            aim = aim / 3.0 if j in ends else (aim + found[j][side]) / 2.0
            found[i] = (aim, -aim) if i == 0 else (-aim, aim)
        return found

    def sampler(self, up) -> PathSampler | None:
        return PathSampler(self, up) if self.segments else None


class PathSampler:
    """A path worked out once for fast sampling; make a new one when the path changes."""

    def __init__(self, path: CameraPath, up) -> None:
        from scipy.interpolate import PchipInterpolator
        self.up = _unit(up)
        self.target = path.target
        keys, m = path.keys, path.segments
        n = len(keys)
        handles = path.handles()
        u = np.linspace(0.0, 1.0, SAMPLES + 1)
        basis = np.stack([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3], 1)
        points, along = [], []
        self.bezier = []
        for i in range(m):
            a, b = keys[i], keys[(i + 1) % n]
            control = np.stack([a.eye, a.eye + handles[i][0], b.eye + handles[(i + 1) % n][1], b.eye])
            self.bezier.append(control)
            points.append(basis @ control)
            along.append(np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[-1], axis=0), axis=1))])
        self.points = points
        arcs = np.array([s[-1] for s in along])
        # A turn on the spot still takes its share of the way.
        lengths = np.maximum(arcs, 0.1 * arcs.mean()) if arcs.max() > 1e-12 else np.ones(m)
        self.along = [s / s[-1] if s[-1] > 1e-12 else np.linspace(0, 1, len(s)) for s in along]
        self.ways = np.r_[0.0, np.cumsum(lengths)]
        self.total = float(self.ways[-1])
        self.length = float(arcs.sum())
        self.duration = path.duration
        self.looped = path.looped
        ease = 0.0 if path.looped else min(max(path.ease, 0.0), self.duration / 2)
        self.ramp = ease / self.duration

        angles = np.array([angles_of(k.forward, k.up, self.up) for k in keys])
        values = np.c_[angles, [k.fovy for k in keys], [k.pivot_dist for k in keys]]
        order = list(range(m + 1))
        if self.looped:
            order = list(range(-2, m + 3))
        rows = values[[i % n for i in order]]
        rows[:, :3] = np.unwrap(rows[:, :3], axis=0)
        rows[:, 4] = np.log(np.maximum(rows[:, 4], 1e-9))
        ways = np.array([self.ways[i % m] + (i // m) * self.total if self.looped else self.ways[i]
                         for i in order])
        self._values = PchipInterpolator(ways, rows, axis=0)
        times = np.r_[0.0, np.cumsum([k.seconds for k in keys[:m]])]
        self._way = None
        if not path.constant:
            if self.looped:
                t = np.array([times[i % m] + (i // m) * self.duration for i in order])
                self._way = PchipInterpolator(t, ways)
            elif m > 1:
                self._way = PchipInterpolator(times, self.ways)
        self.key_times = np.array([self._unease(x / self.duration) * self.duration for x in (
            times if not path.constant else self.ways / self.total * self.duration)])

    def _ease(self, x: float) -> float:
        """Share of the way time made by share ``x`` of the time: speed up, cruise, slow down."""
        q = self.ramp
        if q <= 0:
            return x
        top = 1.0 / (1.0 - q)
        if x < q:
            return top * x * x / (2 * q)
        if x > 1 - q:
            return 1.0 - top * (1 - x) ** 2 / (2 * q)
        return top * (x - q / 2)

    def _unease(self, y: float) -> float:
        q = self.ramp
        if q <= 0:
            return y
        top = 1.0 / (1.0 - q)
        edge = top * q / 2
        if y < edge:
            return math.sqrt(max(0.0, 2 * q * y / top))
        if y > 1 - edge:
            return 1.0 - math.sqrt(max(0.0, 2 * q * (1 - y) / top))
        return y / top + q / 2

    def own_time(self, t: float) -> float:
        """Viewing time -> the time the keyframes' seconds count in (without the easing)."""
        return self._ease(min(max(t / self.duration, 0.0), 1.0)) * self.duration

    def pose(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """(eye, forward, up, fovy, pivot_dist) at ``t`` seconds; a loop wraps around."""
        x = t / self.duration
        x = x % 1.0 if self.looped else min(max(x, 0.0), 1.0)
        x = self._ease(x)
        way = x * self.total if self._way is None else float(self._way(x * self.duration))
        way = min(max(way, 0.0), self.total)
        i = min(int(np.searchsorted(self.ways, way, side="right")) - 1, len(self.ways) - 2)
        part = (way - self.ways[i]) / (self.ways[i + 1] - self.ways[i])
        table = self.along[i]
        u = float(np.interp(part, table, np.linspace(0.0, 1.0, len(table))))
        p = self.bezier[i]
        eye = ((1 - u) ** 3 * p[0] + 3 * u * (1 - u) ** 2 * p[1] + 3 * u * u * (1 - u) * p[2] + u ** 3 * p[3])
        yaw, pitch, roll, fovy, pivot = self._values(way)
        forward, down = axes_of(yaw, pitch, roll, self.up)
        dist = math.exp(pivot)
        if self.target is not None:
            to = self.target - eye
            if np.linalg.norm(to) > 1e-9:
                dist = float(np.linalg.norm(to))
                forward = to / dist
                right = np.cross(forward, self.up)
                if np.linalg.norm(right) < 1e-6:
                    right = np.cross(down, axes_of(yaw, pitch, roll, self.up)[0])
                down = np.cross(forward, _unit(right))
        return eye, forward, _unit(down), float(fovy), dist

    def poses(self, fps: float) -> list[tuple]:
        """A video's frames; a loop's last one is not its first again."""
        n = max(2, int(round(self.duration * fps)))
        return [self.pose(i * self.duration / (n if self.looped else n - 1))[:4] for i in range(n)]


def orbit(center, radius: float, height: float, seconds: float, up, *, start: float = 0.0,
          clockwise: bool = False, fovy: float = 45.0, count: int = 8) -> CameraPath:
    """A closed circle ``height`` above ``center``, looking at it."""
    a, b = plane_basis(up)
    up = _unit(up)
    center = _vec(center)
    keys = []
    for i in range(count):
        t = start + (-1 if clockwise else 1) * 2 * math.pi * i / count
        eye = center + up * height + (a * math.cos(t) + b * math.sin(t)) * radius
        forward = center - eye
        dist = float(np.linalg.norm(forward))
        right = np.cross(forward, up)
        if np.linalg.norm(right) < 1e-9:
            right = a
        keys.append(PathKey(eye, forward, np.cross(forward, right), fovy, dist, seconds / count))
    return CameraPath(keys, closed=True, constant=True, target=center)


class PathEditor:
    """The path of a workspace: editing, undo, handles in the view, and playback."""

    def __init__(self, workspace) -> None:
        self.ws = workspace
        self.path = CameraPath()
        self.shown = False
        self.selected = -1
        self.time = 0.0
        self.playing = False
        self.repeat = False
        self.through = True  # Playing moves the view itself, not only the camera drawn on the path.
        self.active: tuple[str, int] | None = None
        self.hover: tuple[str, int] | None = None
        self.picking = ""  # "orbit" or "target": the next click on the model sets it.
        self.orbit_center: np.ndarray | None = None
        self.orbit_radius = 0.0
        self.orbit_height = 0.0
        self.orbit_seconds = 20.0
        self.orbit_clockwise = False
        self._outside = None  # The view from before playing.
        self._seen: np.ndarray | None = None  # The view as the playback last left it.
        self._undo: list[tuple[dict, int]] = []
        self._drag: dict | None = None
        self._cache: tuple | None = None

    # ---- the path ----

    def sampler(self) -> PathSampler | None:
        up = tuple(float(v) for v in self.ws.vertical())
        if self._cache is None or self._cache[0] != up:
            self._cache = (up, self.path.sampler(up))
        return self._cache[1]

    @property
    def duration(self) -> float:
        return self.path.duration

    def changed(self) -> None:
        self._cache = None
        self.selected = min(self.selected, len(self.path.keys) - 1)
        self.time = min(self.time, self.path.duration)
        if not self.path.segments:
            self.playing = False
        self.ws.revision += 1

    def remember(self) -> None:
        """Call before a change, so that :meth:`undo` can take it back."""
        state = self.path.to_json()
        if not self._undo or self._undo[-1][0] != state:
            self._undo = [*self._undo[-MAX_UNDO + 1:], (state, self.selected)]

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    def undo(self) -> None:
        if self._undo:
            state, self.selected = self._undo.pop()
            self.path = CameraPath.from_json(state)
            self.changed()

    def replace(self, path: CameraPath) -> None:
        self.remember()
        self.pause()
        self._outside = None
        self.path, self.time, self.selected, self.shown = path, 0.0, -1, True
        self.changed()

    def load_json(self, data: dict | None) -> None:
        self.stop(restore=False)
        try:
            self.path = CameraPath.from_json(data)
        except (KeyError, TypeError, ValueError):
            self.path = CameraPath()
        self._undo, self.time, self.selected = [], 0.0, -1
        self.active = self.hover = None
        self.changed()

    def _pace(self) -> float:
        """Seconds a new keyframe takes: the path's own pace, or three."""
        return self.path.duration / self.path.segments if self.path.segments else 3.0

    def add_view(self) -> int:
        """The current view as a keyframe, after the selected one (or at the end)."""
        self.remember()
        at = self.selected + 1 if 0 <= self.selected < len(self.path.keys) else len(self.path.keys)
        self.path.keys.insert(at, PathKey.of(self.ws.current_view(), self._pace()))
        self.selected, self.shown = at, True
        self.changed()
        return at

    def add_at_playhead(self) -> None:
        sampler = self.sampler()
        if sampler is None:
            return
        self.remember()
        eye, forward, up, fovy, pivot = sampler.pose(self.time)
        i = int(np.clip(np.searchsorted(sampler.key_times, self.time, side="right") - 1, 0,
                        self.path.segments - 1))
        key = self.path.keys[i]
        t0, t1 = (sampler.own_time(t) for t in sampler.key_times[i:i + 2])
        part = float(np.clip((sampler.own_time(self.time) - t0) / max(t1 - t0, 1e-9), 0.02, 0.98))
        new = PathKey(eye, forward, up, fovy, pivot, key.seconds * (1 - part))
        key.seconds *= part
        self.path.keys.insert(i + 1, new)
        self.selected = i + 1
        self.changed()

    def remove(self, i: int) -> None:
        if 0 <= i < len(self.path.keys):
            self.remember()
            gone = self.path.keys.pop(i)
            if 0 < i < len(self.path.keys):
                self.path.keys[i - 1].seconds += gone.seconds  # The rest keeps its times.
            self.changed()

    def move(self, i: int, j: int) -> None:
        keys = self.path.keys
        if 0 <= i < len(keys) and 0 <= j < len(keys) and i != j:
            self.remember()
            keys.insert(j, keys.pop(i))
            self.selected = j
            self.changed()

    def set_from_view(self, i: int) -> None:
        self.remember()
        old = self.path.keys[i]
        new = PathKey.of(self.ws.current_view(), old.seconds)
        new.out, new.into = old.out, old.into
        self.path.keys[i] = new
        self.changed()

    def from_views(self, views) -> None:
        pace = self.ws.tour_fly_s
        self.replace(CameraPath([PathKey.of(v, pace) for v in views]))

    def make_orbit(self) -> None:
        center, cam = self.orbit_center, self.ws.rig.cam
        if center is None:
            return
        a, b = plane_basis(self.ws.vertical())
        away = np.asarray(cam.eye, dtype=np.float64) - center
        self.replace(orbit(center, max(self.orbit_radius, 1e-6), self.orbit_height, self.orbit_seconds,
                           self.ws.vertical(), start=math.atan2(float(away @ b), float(away @ a)),
                           clockwise=self.orbit_clockwise, fovy=float(self.ws.rig.fovy)))

    def picked(self, point) -> None:
        """The clicked point of the model, for what :attr:`picking` asked."""
        what, self.picking = self.picking, ""
        point = _vec(point)
        if what == "target":
            self.remember()
            self.path.target = point
            self.changed()
        elif what == "orbit":
            up = _unit(self.ws.vertical())
            away = np.asarray(self.ws.rig.cam.eye, dtype=np.float64) - point
            self.orbit_center = point
            self.orbit_height = float(away @ up)
            self.orbit_radius = max(float(np.linalg.norm(away - up * self.orbit_height)),
                                    0.25 * float(np.linalg.norm(away)))
            self.make_orbit()
            self.play()

    def retime(self, i: int, time: float) -> None:
        """Move keyframe ``i`` to ``time``; its neighbours keep theirs."""
        sampler = self.sampler()
        if sampler is None or not 0 < i < len(sampler.key_times) - 1:
            return
        if self.path.constant:
            # Keep the timing it has now, as each keyframe's own.
            times = [sampler.own_time(t) for t in sampler.key_times]
            for k, dt in zip(self.path.keys, np.diff(times)):
                k.seconds = max(float(dt), 0.05)
            self.path.constant = False
            self.changed()
            sampler = self.sampler()
        a, b = self.path.keys[i - 1], self.path.keys[i]
        both = a.seconds + b.seconds
        before = sum(k.seconds for k in self.path.keys[:i - 1])
        a.seconds = float(np.clip(sampler.own_time(time) - before, 0.05, both - 0.05))
        b.seconds = both - a.seconds
        self.changed()

    # ---- playback ----

    @property
    def editing(self) -> bool:
        """The path and its handles are drawn (not while looking through its camera)."""
        return self.shown and self._outside is None

    @property
    def outside(self):
        """The view playing will give back, while looking through the path's camera."""
        return self._outside

    def _look(self) -> None:
        sampler = self.sampler()
        if sampler is None:
            return
        eye, forward, up, fovy, pivot = sampler.pose(self.time)
        rig = self.ws.rig
        if self._outside is None:
            self._outside = self.ws.current_view()
            rig.leave()
        rig.cam.set_from_view_matrix(view_matrix(eye, forward, up))
        rig.cam.pivot_dist = pivot
        rig.fovy = fovy
        self._seen = self._view_now()

    def _view_now(self) -> np.ndarray:
        cam = self.ws.rig.cam
        return np.concatenate([np.asarray(v, dtype=np.float64) for v in (cam.eye, cam.forward, cam.up)])

    def play(self) -> None:
        if not self.path.segments:
            return
        self.ws.stop_tour()
        if self.time >= self.duration - 1e-6:
            self.time = 0.0
        self.playing, self.shown = True, True
        if self.through:
            self._look()

    def pause(self) -> None:
        self.playing = False

    def stop(self, *, restore: bool = True) -> None:
        """Back to the start, and to the view from before playing."""
        self.playing, self.time = False, 0.0
        self.leave(restore=restore)

    def leave(self, *, restore: bool = True) -> None:
        """Stop looking through the path's camera."""
        view, self._outside = self._outside, None
        if restore and view is not None:
            cam = self.ws.rig.cam
            cam.set_from_view_matrix(view_matrix(view.eye, view.forward, view.up))
            cam.pivot_dist = view.pivot_dist
            self.ws.rig.fovy = view.fovy

    def navigated(self) -> None:
        """The user moved the view: it is theirs again, from where it is."""
        if self._outside is not None:
            self.playing = False
            self.ws.rig.fovy = self._outside.fovy
            self._outside = None

    def show_all(self) -> None:
        """Fly to where the whole path is in view, from above its side."""
        if not self.path.keys:
            return
        sampler, up = self.sampler(), _unit(self.ws.vertical())
        pts = np.concatenate(sampler.points) if sampler else np.array([k.eye for k in self.path.keys])
        pts = np.concatenate([pts, [p for _, p in self.positions()]])
        low, high = pts.min(0), pts.max(0)
        center, size = (low + high) / 2, max(float(np.linalg.norm(high - low)) / 2, 1e-3)
        self.stop()
        flat = np.asarray(self.ws.rig.cam.forward, dtype=np.float64)
        flat = flat - up * float(flat @ up)
        ahead = _unit(flat) if np.linalg.norm(flat) > 1e-3 else plane_basis(up)[0]
        forward = _unit(ahead - 0.9 * up)
        dist = 1.25 * size / math.sin(math.radians(min(self.ws.rig.fovy, 90.0)) / 2)
        self.ws.go_to(SavedView("Path", tuple(center - forward * dist), tuple(forward),
                                tuple(tilted(forward, up, 0.0)), dist, float(self.ws.rig.fovy)))

    def set_through(self, on: bool) -> None:
        self.through = on
        if not on:
            self.leave()
        elif self.playing:
            self._look()

    def seek(self, time: float) -> None:
        self.time = float(np.clip(time, 0.0, self.duration))
        if self.through:
            self._look()

    def update(self, dt: float) -> bool:
        """Advance the playback; True if the view moved."""
        if self._outside is not None and not np.allclose(self._view_now(), self._seen, rtol=1e-9, atol=1e-9):
            self.navigated()
        if not self.playing:
            return False
        self.time += dt
        if self.time >= self.duration:
            if self.repeat or self.path.looped:
                self.time %= self.duration
            else:
                self.time, self.playing = self.duration, False
        if self.through:
            self._look()
            return True
        return False

    # ---- handles in the view ----

    def positions(self) -> list[tuple[tuple[str, int], np.ndarray]]:
        """The handles there are now, the ones to prefer under the cursor first."""
        out = []
        keys, i = self.path.keys, self.selected
        if 0 <= i < len(keys):
            k = keys[i]
            if self.path.target is None:
                out.append(((AIM, i), k.eye + k.forward * self.aim_length(k)))
            if len(keys) > 1:
                handle = self.path.handles()[i]
                if self.path.looped or i < len(keys) - 1:
                    out.append(((OUT, i), k.eye + handle[0]))
                if self.path.looped or i > 0:
                    out.append(((IN, i), k.eye + handle[1]))
        out += [((KEY, j), k.eye) for j, k in enumerate(keys)]
        if self.path.target is not None:
            out.append(((TARGET, 0), self.path.target))
        return out

    def aim_length(self, key: PathKey) -> float:
        """How far the aim handle stands: in proportion to the path, not to the distance looked at."""
        pts = np.array([k.eye for k in self.path.keys])
        span = float(np.linalg.norm(np.ptp(pts, axis=0)))
        return 0.2 * span if span > 1e-9 else max(key.pivot_dist * 0.3, 1e-6)

    def hit(self, x: float, y: float, viewport, radius: float) -> tuple[str, int] | None:
        if not self.editing:
            return None
        project = self.ws.projector(viewport)
        best, best_d = None, radius * radius
        for handle, p in self.positions():
            q = project(p)
            if q is None:
                continue
            d = (q[0] - x) ** 2 + (q[1] - y) ** 2
            if d >= radius * radius:
                continue
            if handle[0] == KEY:  # Over the ring and handles that a view along the camera puts on top of it.
                d -= KEY_FIRST_PX ** 2
            if d < best_d:
                best, best_d = handle, d
        return best

    def press(self, x: float, y: float, viewport, radius: float) -> bool:
        handle = self.hit(x, y, viewport, radius)
        if handle is None:
            return False
        if handle[0] == KEY:
            self.selected = handle[1]
        self.active = handle
        self._drag = {"point": dict(self.positions())[handle].copy(), "mode": None, "moved": False,
                      "press": (x, y), "before": copy.deepcopy(self.path)}
        return True

    def drag(self, x: float, y: float, viewport, *, vertical: bool = False) -> bool:
        """The grabbed handle follows the cursor on the plane that faces the view through it, so it
        comes no nearer and goes no further (Shift: straight up and down)."""
        s = self._drag
        if s is None or self.active is None:
            return False
        if not s["moved"]:
            if abs(x - s["press"][0]) + abs(y - s["press"][1]) < 4:
                return False
            self.remember()
            s["moved"] = True
        origin = np.asarray(self.ws.rig.cam.eye, dtype=np.float64)
        ray = np.asarray(self.ws.rig.ray(x, y, viewport), dtype=np.float64)
        up = _unit(self.ws.vertical())
        if s["mode"] is None or s["mode"][0] != vertical:
            point = s["point"] if s["mode"] is None else dict(self.positions())[self.active].copy()
            normal = None if vertical else _unit(point - origin)
            start_ray = ray if s["mode"] is not None else np.asarray(
                self.ws.rig.ray(*s["press"], viewport), dtype=np.float64)
            anchor = (_line_param(origin, start_ray, point, up) if vertical
                      else _ray_plane(origin, start_ray, point, normal))
            if anchor is None:
                return False
            s["mode"] = (vertical, point, normal, anchor)
        _, point, normal, anchor = s["mode"]
        if vertical:
            t = _line_param(origin, ray, point, up)
            if t is None:
                return False
            place = point + up * (t - anchor)
        else:
            p = _ray_plane(origin, ray, point, normal)
            if p is None:
                return False
            place = point + (p - anchor)
        self._put(place)
        return True

    def _put(self, place: np.ndarray) -> None:
        kind, i = self.active
        if kind == TARGET:
            self.path.target = place
        else:
            key = self.path.keys[i]
            if kind == KEY:
                key.eye = place
            elif kind == AIM:
                self.aim_at(key, place)
            else:
                out, into = (h.copy() for h in self.path.handles()[i])
                new = place - key.eye
                if np.linalg.norm(new) < 1e-9:
                    return
                # The two stay in line, so that the path has no corner; each keeps its length.
                if kind == OUT:
                    key.out, key.into = new, -_unit(new) * np.linalg.norm(into)
                else:
                    key.out, key.into = -_unit(new) * np.linalg.norm(out), new
        self.changed()

    def aim_at(self, key: PathKey, place) -> None:
        """Turn ``key`` towards ``place``, keeping its tilt."""
        up = self.ws.vertical()
        forward = np.asarray(place, dtype=np.float64) - key.eye
        if np.linalg.norm(forward) < 1e-9:
            return
        down = tilted(forward, up, tilt_of(key.forward, key.up, up))
        if down is not None:
            key.forward, key.up = _unit(forward), down

    def set_tilt(self, key: PathKey, degrees: float) -> None:
        down = tilted(key.forward, self.ws.vertical(), math.radians(degrees))
        if down is not None:
            key.up = down
            self.changed()

    def release(self) -> None:
        self.active, self._drag = None, None
