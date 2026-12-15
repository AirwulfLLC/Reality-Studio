"""Camera paths: the curve, its timing and rotations, the orbit, editing and playback."""
from __future__ import annotations

import math

import numpy as np
import pytest
from test_project_file import _rig

from engine.frontend import project as P
from engine.frontend.viewer import campath as C
from engine.frontend.viewer.ui.dock import Rect
from engine.frontend.viewer.workspace import Workspace

UP = np.array([0.0, 0.0, 1.0])
VP = Rect(100.0, 50.0, 800.0, 600.0)


def _key(eye, yaw=0.0, pitch=0.0, tilt=0.0, **kw):
    f, _ = C.axes_of(math.radians(yaw), math.radians(pitch), 0.0, UP)
    down = C.tilted(f, UP, math.radians(tilt))
    return C.PathKey(eye, f, down, **kw)


def _path(**kw):
    return C.CameraPath([_key((0, 0, 0)), _key((10, 0, 0), 40, -20), _key((10, 30, 5), 170, -60, fovy=60),
                         _key((-5, 30, 5), -150, -10)], **kw)


def _speeds(sampler, n=2000):
    eyes = np.array([sampler.pose(t)[0] for t in np.linspace(0, sampler.duration, n)])
    return np.linalg.norm(np.diff(eyes, axis=0), axis=1) * (n - 1) / sampler.duration


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (130, -35, 0), (-170, -90, 0), (20, -97, 0), (75, 40, 25),
                                            (10, -90, 8)])
def test_angles_round_trip_through_straight_down(yaw, pitch, roll) -> None:
    f, down = C.axes_of(*np.radians([yaw, pitch, roll]), UP)
    assert abs(f @ down) < 1e-12 and np.linalg.norm(f) == pytest.approx(1)
    assert np.allclose(np.degrees(C.angles_of(f, down, UP)), (yaw, pitch, roll), atol=1e-9)


def test_level_camera_has_screen_down_below() -> None:
    f, down = C.axes_of(0.3, 0.0, 0.0, UP)
    assert np.allclose(down, -UP)
    assert C.tilt_of(f, down, UP) == pytest.approx(0)
    assert C.tilt_of(f, C.tilted(f, UP, 0.4), UP) == pytest.approx(0.4)


@pytest.mark.parametrize("kw", [{}, {"closed": True}, {"constant": False}, {"constant": False, "closed": True},
                                {"ease": 0.0}])
def test_path_passes_through_its_keyframes(kw) -> None:
    path = _path(**kw)
    s = path.sampler(UP)
    assert len(s.key_times) == path.segments + 1
    for i, t in enumerate(s.key_times[:len(path.keys)]):
        eye, forward, down, fovy, _ = s.pose(t)
        k = path.keys[i]
        assert np.allclose(eye, k.eye, atol=1e-4), i
        assert np.allclose(forward, k.forward, atol=1e-4) and np.allclose(down, k.up, atol=1e-4)
        assert fovy == pytest.approx(k.fovy, abs=1e-3)


def test_constant_speed_and_soft_ends() -> None:
    v = _speeds(_path(ease=0.0).sampler(UP))
    assert v.max() / v.min() < 1.02
    s = _path(ease=2.0).sampler(UP)
    v = _speeds(s)
    assert v[0] < 0.02 * v.max() and v[-1] < 0.02 * v.max()
    middle = v[len(v) // 3:2 * len(v) // 3]
    assert middle.max() / middle.min() < 1.02


@pytest.mark.parametrize("kw", [{"ease": 0.0}, {"constant": False, "ease": 0.0}, {"constant": False, "closed": True}])
def test_motion_never_jumps(kw) -> None:
    path = _path(**kw)
    if not path.constant:
        path.keys[1].seconds = 1.0
    s = path.sampler(UP)
    poses = [s.pose(t) for t in np.linspace(0, s.duration * (1 - 1e-9 if path.closed else 1), 6000)]
    for part in (0, 1, 2):
        step = np.linalg.norm(np.diff([p[part] for p in poses], axis=0), axis=1)
        assert step.max() < 0.12  # 32 m in one second, sampled 700 times.
    # The speed has no jumps either.
    v = _speeds(s, 6000)
    assert np.abs(np.diff(v)).max() < 0.05 * v.max()


def test_level_keyframes_keep_the_horizon_level() -> None:
    s = _path().sampler(UP)
    for t in np.linspace(0, s.duration, 200):
        _, f, down, _, _ = s.pose(t)
        assert abs(np.cross(down, f) @ UP) < 1e-9


def test_turning_on_the_spot_takes_time() -> None:
    path = C.CameraPath([_key((0, 0, 0)), _key((0, 0, 0), 90), _key((10, 0, 0), 90)], ease=0.0)
    s = path.sampler(UP)
    assert s.key_times[1] > 0.02 * s.duration
    still = C.CameraPath([_key((0, 0, 0)), _key((0, 0, 0), 90)], ease=0.0).sampler(UP)
    yaw = math.degrees(C.angles_of(*still.pose(still.duration / 2)[1:3], UP)[0])
    assert 30 < yaw < 60


def test_orbit_is_a_circle_that_looks_at_its_centre() -> None:
    centre = np.array([3.0, -2.0, 1.0])
    path = C.orbit(centre, 10.0, 4.0, 16.0, UP)
    s = path.sampler(UP)
    assert s.duration == pytest.approx(16.0)
    for t in np.linspace(0, 16, 160):
        eye, f, down, _, dist = s.pose(t)
        flat = eye - centre
        assert math.hypot(flat[0], flat[1]) == pytest.approx(10.0, rel=0.005)
        assert flat[2] == pytest.approx(4.0)
        assert np.allclose(f * dist, -flat) and abs(np.cross(down, f) @ UP) < 1e-9
    poses = path.sampler(UP).poses(30)
    assert len(poses) == 480
    steps = np.linalg.norm(np.diff([p[0] for p in [*poses, poses[0]]], axis=0), axis=1)
    assert steps.max() / steps.min() < 1.02  # The seam too.
    right = C.orbit(centre, 10.0, 4.0, 16.0, UP, clockwise=True).keys
    assert np.allclose(right[1].eye, path.keys[-1].eye)


def test_json_round_trip_and_project(tmp_path) -> None:
    ws = Workspace(_rig())
    ws.path.path = _path(closed=True, constant=False, target=np.array([1.0, 2.0, 3.0]))
    ws.path.path.keys[1].out, ws.path.path.keys[1].into = np.array([1.0, 0, 0]), np.array([-2.0, 0, 0])
    file = P.save_project(ws.to_project(P.Project()), tmp_path / "p.perfgs")
    other = Workspace(_rig())
    other.from_project(P.load_project(file))
    got, want = other.path.path.to_json(), ws.path.path.to_json()
    for a, b in zip(got.pop("keys"), want.pop("keys"), strict=True):
        assert a == {k: pytest.approx(v, abs=1e-12) for k, v in b.items()}
    assert got == want
    other.reset()
    assert not other.path.path.keys


def _editor():
    ws = Workspace(_rig())
    cam = ws.rig.cam
    cam.orbit(0, 50)
    for step in (-2.0, 0.0, 2.0):
        view = ws.current_view()
        view.eye = tuple(np.asarray(cam.pivot) + np.asarray(cam.right) * step)
        ws.path.path.keys.append(C.PathKey.of(view))
    ws.path.shown = True
    ws.path.changed()
    return ws, ws.path


def test_keyframes_and_handles_are_dragged_in_the_view() -> None:
    ws, e = _editor()
    project = ws.projector(VP)
    x, y, _ = project(e.path.keys[1].eye)
    before = e.path.to_json()
    assert e.press(x + 2, y, VP, 14.0) and e.active == (C.KEY, 1) and e.selected == 1
    assert not e.drag(x + 3, y, VP)  # A click selects without moving.
    assert e.drag(x + 62, y, VP)
    e.release()
    nx, ny, _ = project(e.path.keys[1].eye)
    assert nx == pytest.approx(x + 60, abs=1.0) and ny == pytest.approx(y, abs=1.0)
    e.undo()
    assert e.path.to_json() == before

    height = e.path.keys[1].eye @ ws.vertical()
    assert e.press(x, y, VP, 14.0) and e.drag(x, y - 40, VP, vertical=True)
    moved = e.path.keys[1].eye
    assert abs(moved @ ws.vertical() - height) > 1e-3
    flat = np.cross(moved - np.asarray(before["keys"][1]["eye"]), ws.vertical())
    assert np.allclose(flat, 0, atol=1e-9)
    e.release()
    e.undo()

    e.selected = 1
    handle = dict(e.positions())[(C.OUT, 1)]
    hx, hy, _ = project(handle)
    assert e.press(hx, hy, VP, 14.0) and e.active == (C.OUT, 1) and e.drag(hx, hy + 50, VP)
    k = e.path.keys[1]
    assert np.allclose(np.cross(k.out, k.into), 0, atol=1e-9) and k.out @ k.into < 0  # No corner.


@pytest.mark.parametrize("pitch", [-40, 0, 25])
def test_a_dragged_keyframe_stays_on_the_plane_facing_the_view(pitch) -> None:
    ws, e = _editor()
    ws.rig.cam.orbit(35, pitch)
    eye = np.array(ws.rig.cam.eye, dtype=float)
    key = e.path.keys[2].eye.copy()
    x, y, _ = ws.projector(VP)(key)
    assert e.press(x, y, VP, 14.0) and e.active == (C.KEY, 2)
    for dx, dy in ((30, -80), (-150, 120), (90, 60)):
        assert e.drag(x + dx, y + dy, VP)
        place = e.path.keys[2].eye
        assert abs((place - key) @ C._unit(key - eye)) < 1e-9
        assert np.allclose(ws.projector(VP)(place)[:2], (x + dx, y + dy), atol=0.01)


def test_the_keyframe_is_grabbed_where_its_ring_covers_it() -> None:
    ws, e = _editor()
    e.selected = 1  # It looks the way the view does: its ring is right behind it.
    x, y, _ = ws.projector(VP)(e.path.keys[1].eye)
    assert e.press(x, y, VP, 14.0) and e.active == (C.KEY, 1)


def test_aiming_turns_the_camera_and_keeps_its_tilt() -> None:
    ws, e = _editor()
    k = e.path.keys[0]
    e.set_tilt(k, 12.0)
    e.aim_at(k, k.eye + np.array([3.0, 1.0, 0.5]))
    assert np.allclose(k.forward, C._unit([3.0, 1.0, 0.5]))
    assert math.degrees(C.tilt_of(k.forward, k.up, ws.vertical())) == pytest.approx(12.0)
    f = k.forward.copy()
    e.set_tilt(k, -5.0)
    assert np.allclose(k.forward, f)


@pytest.mark.parametrize("constant", [True, False])
def test_retiming_moves_one_keyframe_only(constant) -> None:
    _, e = _editor()
    e.path.constant = constant
    e.changed()
    total = e.duration
    target = e.sampler().key_times[1] + 1.0
    e.retime(1, target)
    times = e.sampler().key_times
    assert times[1] == pytest.approx(target, abs=1e-6) and e.duration == pytest.approx(total)
    e.retime(1, 1e9)
    assert e.sampler().key_times[1] < total


def test_adding_and_removing_keyframes() -> None:
    _, e = _editor()
    total = e.duration
    pose = e.sampler().pose(2.0)
    e.time = 2.0
    e.add_at_playhead()
    assert len(e.path.keys) == 4 and e.duration == pytest.approx(total)
    assert np.allclose(e.path.keys[e.selected].eye, pose[0])
    e.remove(e.selected)
    assert len(e.path.keys) == 3 and e.duration == pytest.approx(total)
    while e.path.keys:
        e.remove(0)
    assert e.sampler() is None and not e.playing
    e.play()
    e.seek(1.0)
    assert not e.playing and e.positions() == []


def test_playing_moves_the_view_and_stop_gives_it_back() -> None:
    ws, e = _editor()
    eye = np.array(ws.rig.cam.eye)
    e.play()
    for _ in range(10):
        assert ws.update(0.1)
    assert np.allclose(ws.rig.cam.eye, e.sampler().pose(1.0)[0], atol=1e-6) and not e.editing
    assert np.allclose(ws.to_project(P.Project()).camera.eye, eye)  # A save meanwhile keeps the user's view.
    e.stop()
    assert np.allclose(ws.rig.cam.eye, eye) and e.editing and e.time == 0
    e.play()
    for _ in range(200):
        ws.update(0.1)
    assert not e.playing and e.time == pytest.approx(e.duration)
    e.repeat = True
    e.play()
    for _ in range(200):
        ws.update(0.1)
    assert e.playing
    e.stop()
    e.set_through(False)
    e.play()
    ws.update(0.1)
    assert np.allclose(ws.rig.cam.eye, eye) and e.editing and e.time > 0


def test_moving_the_view_takes_it_over() -> None:
    ws, e = _editor()
    e.play()
    ws.update(0.5)
    ws.rig.cam.orbit(30, 0)
    eye = np.array(ws.rig.cam.eye)
    ws.update(0.1)
    assert not e.playing and e.editing and np.allclose(ws.rig.cam.eye, eye)


def test_orbit_from_a_click_starts_at_the_camera() -> None:
    ws, e = _editor()
    eye = np.array(ws.rig.cam.eye)
    e.picking = "orbit"
    e.picked(ws.rig.cam.pivot)
    assert e.path.looped and not e.picking and len(e.path.keys) == 8
    assert np.allclose(e.path.keys[0].eye, eye, atol=1e-6) and e.playing
    e.show_all()
    while ws.fly is not None:
        ws.update(0.1)
    assert e.editing
    for _, p in e.positions():
        x, y, _ = ws.projector(VP)(p)
        assert VP.x < x < VP.x + VP.w and VP.y < y < VP.y + VP.h
    e.undo()
    assert len(e.path.keys) == 3
