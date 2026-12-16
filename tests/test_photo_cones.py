"""Where the photos were taken, in the 3D view: their cones, and a click on one."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from engine.data.dataset import simple_camera
from engine.frontend.viewer.camera import camera_pose
from engine.frontend.viewer.ui.scene_tools import photo_cones
from engine.frontend.viewer.workspace import Workspace


def _cameras(n=4):
    return [simple_camera(width=32, height=16, eye=(10.0 * i, 0.0, 5.0), target=(10.0 * i, 1.0, 0.0),
                          up=(0.0, 1.0, 0.0), fovy_degrees=60.0) for i in range(n)]


def test_a_cone_starts_at_the_eye_and_ends_at_the_corners_of_the_photo():
    cameras = _cameras()
    points, size = photo_cones(cameras, 1000.0)
    assert points.shape == (4, 5, 3) and np.isclose(size, 3.3)
    for c, p in zip(cameras, points):
        np.testing.assert_allclose(p[0], camera_pose(c.view_matrix)[0], atol=1e-4)
        clip = np.c_[p[1:], np.ones(4)] @ (np.asarray(c.proj_matrix) @ np.asarray(c.view_matrix)).T
        np.testing.assert_allclose(np.abs(clip[:, :2] / clip[:, 3:]), 1.0, atol=1e-3)
    assert photo_cones(cameras, 10.0)[1] == 0.4 and np.isfinite(photo_cones(cameras[:1], 10.0)[0]).all()


def test_a_click_on_a_cone_compares_with_its_photo():
    cams = _cameras()
    snapped, said = [], []
    rig = SimpleNamespace(sets=(SimpleNamespace(cameras=[("a", cams[0])]),
                                SimpleNamespace(cameras=[("b", cams[1]), ("c", cams[2])])),
                          set_index=0, snap_to=snapped.append, cam=SimpleNamespace())
    ws = Workspace(rig, notify=said.append)
    assert not ws.click_photo(50, 50)
    ws.photo_spots = np.array([[10.0, 10, 8], [1e9, 1e9, 8], [50, 50, 8]])
    assert ws.photo_at(30, 30) is None and ws.photo_at(54, 50).name == "c"
    ws.inspect = True
    assert ws.photo_at(50, 50) is None
    ws.inspect, ws.overlay_mode = False, "blend"
    assert ws.click_photo(52, 50)
    assert (rig.set_index, snapped, ws.overlay.name, ws.overlay_mode) == (1, [1], "c", "swipe") and said
