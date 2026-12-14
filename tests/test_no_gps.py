"""Photos without GPS: aligned from the matches alone, in a level frame with no coordinate system."""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from engine.survey import align as A
from engine.survey.frame import SiteFrame
from engine.survey.pairs import ALL_PAIRS_UP_TO, UNLOCATED_WINDOW, PhotoSet
from engine.survey.photos import read_photo


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * k @ k


def test_unplaced_frame_has_no_crs():
    f = SiteFrame.unplaced()
    assert f.local and f.crs == "local"
    assert SiteFrame.from_json(f.to_json()).local
    with pytest.raises(ValueError):
        f.to_lonlat(0.0, 0.0)
    assert not SiteFrame.around(45.0, 10.0, 100.0).local


def test_read_photo_without_gps(tmp_path: Path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(path)
    assert read_photo(path) is None
    p = read_photo(path, need_gps=False)
    assert p is not None and not p.located


@pytest.mark.parametrize("tilt", [0.0, 35.0, 170.0])
def test_level_turns_cameras_up(tilt):
    # Nadir cameras 30 m over a ground plane, in a frame tilted and scaled at random.
    rng = np.random.default_rng(1)
    nadir = np.diag([1.0, -1.0, -1.0])  # camera z looks down, x level
    centres = np.c_[rng.uniform(0, 100, (20, 2)), np.full(20, 30.0)]
    ground = np.c_[rng.uniform(0, 100, (200, 2)), np.zeros(200)]
    r = _rot(np.array([1.0, 0.0, 0.0]), tilt) @ _rot(np.array([0.0, 0.0, 1.0]), 40.0)
    s = 0.07
    rotations = np.array([nadir @ _rot(np.array([0.0, 0.0, 1.0]), h).T @ r.T for h in rng.uniform(0, 360, 20)])
    fit = A.level(s * centres @ r.T, rotations, ground=s * ground @ r.T)
    placed, floor = fit.apply(s * centres @ r.T), fit.apply(s * ground @ r.T)
    assert fit.local and fit.trusted
    assert np.allclose(placed[:, 2], placed[0, 2]) and placed[0, 2] > 0
    assert abs(np.median(floor[:, 2])) < 1e-6
    assert np.allclose(placed[:, :2].mean(axis=0), 0.0, atol=1e-9)


def test_level_one_heading():
    # A straight line flown with one heading: the x axes alone do not fix up.
    r = _rot(np.array([0.0, 1.0, 0.0]), 50.0)
    nadir = np.diag([1.0, -1.0, -1.0])
    centres = np.c_[np.zeros(10), np.arange(10.0), np.full(10, 30.0)] @ r.T
    fit = A.level(centres, np.tile(nadir @ r.T, (10, 1, 1)))
    assert np.allclose(fit.rotation @ r @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], atol=1e-9)


def test_level_sets_spacing():
    centres = np.c_[np.arange(10) * 0.5, np.zeros(10), np.ones(10)]
    rotations = np.tile(np.diag([1.0, -1.0, -1.0]), (10, 1, 1))
    fit = A.level(centres, rotations, spacing=5.0)
    assert fit.scale == pytest.approx(10.0)


def _photos(n):
    from engine.survey.photos import Photo
    return [Photo(name=f"p{i:03d}.jpg", path=Path(f"p{i:03d}.jpg"), lat=float("nan"), lon=float("nan"),
                  alt=float("nan"), width=8, height=8, stream="s", order=i) for i in range(n)]


def test_unlocated_pairs():
    small = PhotoSet()
    ps = _photos(10)
    for p in ps:
        p.xyz = (0.0, 0.0, 0.0)
    small.add(ps)
    assert len(small.pairs()) == 45
    big = PhotoSet()
    ps = _photos(ALL_PAIRS_UP_TO + 50)
    for p in ps:
        p.xyz = (0.0, 0.0, 0.0)
    big.add(ps)
    pairs = big.pairs()
    assert ("p000.jpg", f"p{UNLOCATED_WINDOW:03d}.jpg") in pairs
    assert ("p000.jpg", f"p{UNLOCATED_WINDOW + 1:03d}.jpg") not in pairs
