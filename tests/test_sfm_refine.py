"""Keystone's refinement rounds of ``engine.sfm.refine`` on synthetic scenes."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm import reference as ref
from engine.sfm.refine import (SETTLED, Options, Refinement, components, configure, free_indices, moved, refine,
                               squared_errors)
from test_sfm_tracks import gpu_tracks, make_track_scene


def perturbed_scene(name: str, seed: int):
    scene = make_track_scene(name, seed)
    true = scene["rotations"].copy(), scene["translations"].copy(), scene["params"].copy()
    rng = np.random.default_rng(seed + 100)
    centres = -np.einsum("nji,nj->ni", scene["rotations"], scene["translations"])
    rotations = ref.so3_exp(rng.normal(0, 0.004, (len(centres), 3))) @ scene["rotations"]
    centres = centres + rng.normal(0, 0.3, centres.shape)
    scene["rotations"], scene["translations"] = rotations, -np.einsum("nij,nj->ni", rotations, centres)
    scene["params"] = scene["params"] * np.r_[1.01, 1.01, np.ones(scene["params"].shape[1] - 2)]
    return scene, true


def centres_of(rotations, translations):
    return -np.einsum("nji,nj->ni", rotations, translations)


def similarity_error(src, dst) -> np.ndarray:
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, d, vt = np.linalg.svd(b.T @ a)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ sign @ vt
    s = np.trace(np.diag(d) @ sign) / (a * a).sum()
    return np.linalg.norm(s * a @ rot.T - b, axis=1)


def test_free_indices_and_components():
    assert free_indices("OPENCV", True, False, True) == [0, 1, 4, 5, 6, 7]
    assert free_indices("FULL_OPENCV", True, True, True, limit=9) == list(range(9))
    assert free_indices("PINHOLE", False, True, False) == [2, 3]
    labels = components(6, np.array([[0, 1], [1, 2], [4, 5]]))
    assert labels[3] == -1 and labels[0] == labels[1] == labels[2] and labels[4] == labels[5] != labels[0]


@pytest.mark.parametrize("name", ["OPENCV", "FULL_OPENCV"])
def test_rounds_recover_the_cameras(gpu_device, name):
    scene, (rotations, translations, params) = perturbed_scene(name, 7)
    tracks = gpu_tracks(gpu_device, scene)
    refinement = Refinement(tracks, Options())
    focal = free_indices(name, True, False, False)
    configure(tracks, Options())
    assert refinement.run(focal)
    s = tracks.state
    assert refinement.bundles and all(b["final_cost"] <= b["initial_cost"] for b in refinement.bundles)
    keypoints, points, _ = tracks.observations()
    xyz = tracks.read()[1]
    errors = np.sqrt(squared_errors(tracks, keypoints, xyz[points]))
    assert np.isfinite(errors).all() and errors.mean() < 1.0
    truth = centres_of(rotations, translations)
    before = similarity_error(centres_of(scene["rotations"], scene["translations"]), truth)
    shift = similarity_error(centres_of(s.rotations, s.translations), truth)
    assert np.median(shift) < 0.2 * np.median(before) and shift.max() < 0.15
    focal_error = np.abs(s.params[:, :2] / params[:, :2] - 1)
    assert focal_error.max() < 0.8 * 0.01  # Started 1 % off; focal and height trade off over flat ground.
    assert tracks.live_points() > 200


def test_moved_ignores_a_common_similarity_and_sees_one_clip_slide():
    before = np.random.default_rng(0).normal(0, 10, (60, 3))
    turn = ref.so3_exp(np.array([[0.3, -0.2, 0.5]]))[0]
    after = 2.5 * before @ turn.T + [4.0, -7.0, 1.0]
    assert moved(before, after) < 1e-9
    after[:6] += [1.0, 0.0, 0.0]
    assert moved(before, after) > 10 * SETTLED


def test_more_rounds_while_the_cameras_move(gpu_device):
    """One round leaves the cameras moving; more follow until they rest, and none after that."""
    scene, _ = perturbed_scene("OPENCV", 7)
    options = Options(num_rounds=1, extra_rounds=6, ba_function_tolerance=1e-6, ba_max_iterations=200)
    tracks = gpu_tracks(gpu_device, scene)
    configure(tracks, options)
    refinement = Refinement(tracks, options)
    assert refinement.run([])
    assert 1 < len(refinement.moves) < 7
    assert all(m >= SETTLED for m in refinement.moves[:-1]) and refinement.moves[-1] < SETTLED


def test_gauge_keeps_the_first_image(gpu_device):
    scene, _ = perturbed_scene("OPENCV", 3)
    tracks = gpu_tracks(gpu_device, scene)
    first = scene["rotations"][0].copy(), scene["translations"][0].copy()
    params = scene["params"].copy()
    assert refine(tracks, False, False, False, Options(num_rounds=1))
    np.testing.assert_array_equal(tracks.state.rotations[0], first[0])
    np.testing.assert_array_equal(tracks.state.translations[0], first[1])
    np.testing.assert_array_equal(tracks.state.params, params)


def test_points_go_to_the_state_and_back(gpu_device):
    scene = make_track_scene("PINHOLE", 2)
    tracks = gpu_tracks(gpu_device, scene)
    tracks.triangulate_images(np.ones(len(scene["rotations"]), bool))
    point_of, xyz, alive = tracks.read()
    ids = np.flatnonzero(alive)[::2]
    tracks.export_points(ids)
    np.testing.assert_allclose(tracks.state.read_points(), xyz[ids], rtol=0, atol=1e-9)
    tracks.import_points()
    np.testing.assert_allclose(tracks.read()[1], xyz, rtol=0, atol=1e-9)


def test_short_tracks_go(gpu_device):
    scene = make_track_scene("PINHOLE", 4)
    tracks = gpu_tracks(gpu_device, scene)
    tracks.triangulate_images(np.ones(len(scene["rotations"]), bool))
    tracks.kill_short(4)
    tracks.compact()
    point_of = tracks.read_point_of()
    assert np.bincount(point_of[point_of >= 0]).min() >= 4
    assert tracks.live_points() == tracks.num_points > 0
