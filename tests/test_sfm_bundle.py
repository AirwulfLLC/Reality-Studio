"""Bundle adjustment of ``engine.sfm.bundle`` against the float64 reference of Keystone's."""
from __future__ import annotations

import numpy as np
import pytest

from engine.sfm import reference as ref
from engine.sfm import bundle
from engine.sfm.bundle import BundleAdjustment, Options, bundle_adjust
from engine.sfm.state import SceneState
from test_sfm_camera import make_scene

FREE = {"PINHOLE": [0, 1, 2, 3], "OPENCV": [0, 1, 2, 3, 4, 5], "FULL_OPENCV": [0, 1, 2, 3, 4, 5, 6, 7, 8]}


def perturbed(name, seed):
    scene = make_scene(name, seed, offset=(30.0, -20.0, 5.0))
    order = np.argsort(scene["obs_point"], kind="stable")
    for key in ("obs_image", "obs_point", "obs_xy"):
        scene[key] = scene[key][order]
    rng = np.random.default_rng(seed + 100)
    n = len(scene["rotations"])
    scene["rotations"] = ref.so3_exp(rng.normal(0, 2e-3, (n, 3))) @ scene["rotations"]
    scene["translations"] = scene["translations"] + rng.normal(0, 0.05, (n, 3))
    scene["points"] = scene["points"] + rng.normal(0, 0.05, scene["points"].shape)
    scene["params"] = scene["params"] * (1 + rng.normal(0, 1e-3, scene["params"].shape))
    return scene


def state_of(device, name, scene):
    return SceneState(device, name, scene["params"], scene["image_camera"], scene["rotations"],
                      scene["translations"], scene["points"], scene["obs_image"], scene["obs_point"],
                      scene["obs_xy"])


def reference_problem(name, scene, free, constant, fixed):
    return ref.Problem(name, scene["params"], scene["image_camera"], scene["obs_image"], scene["obs_point"],
                       scene["obs_xy"], free, constant, fixed)


def reference_adjust(name, scene, free, constant, fixed, **kw):
    return ref.bundle_adjust(name, scene["params"], scene["image_camera"], scene["rotations"],
                             scene["translations"], scene["points"], scene["obs_image"], scene["obs_point"],
                             scene["obs_xy"], free, constant, fixed, **kw)


@pytest.mark.parametrize("name", list(FREE))
def test_reaches_the_minimum_of_the_reference(gpu_device, name):
    scene = perturbed(name, 11)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    fixed = [(1, 0)]
    free = FREE[name]
    best, _ = reference_adjust(name, scene, free, constant, fixed, max_iterations=200, function_tolerance=1e-14,
                               gradient_tolerance=1e-10)
    stopped, _ = reference_adjust(name, scene, free, constant, fixed, max_iterations=50, function_tolerance=1e-6)
    problem = reference_problem(name, scene, free, constant, fixed)
    minimum, initial = problem.evaluate(best), problem.evaluate(
        (scene["rotations"], scene["translations"], scene["params"], scene["points"]))

    state = state_of(gpu_device, name, scene)
    summary = bundle_adjust(state, free, constant, fixed, max_iterations=50, function_tolerance=1e-6)
    adjusted = (state.rotations, state.translations, state.params, state.read_points())
    cost = problem.evaluate(adjusted)
    assert summary["iterations"] > 0 and abs(summary["initial_cost"] - initial) < 1e-4 * initial
    assert cost - minimum < 1e-5 * minimum
    # The GPU sums float32 costs: a function-tolerance stop is decided within ~2e-6 of the cost.
    assert cost - minimum < max(3 * (problem.evaluate(stopped) - minimum), 4e-6 * minimum)
    assert np.array_equal(state.rotations[0], scene["rotations"][0])
    assert np.array_equal(state.translations[0], scene["translations"][0])
    assert state.translations[1][0] == scene["translations"][1][0]
    def centres(values):
        return -np.einsum("nji,nj->ni", values[0], values[1])

    reference_distance = np.abs(centres(stopped) - centres(best)).max()
    assert np.abs(centres(adjusted) - centres(best)).max() < max(2 * reference_distance, 1e-3)


def test_constant_cameras_and_unrefined_intrinsics_stay(gpu_device):
    name = "OPENCV"
    scene = perturbed(name, 12)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[:2] = True
    state = state_of(gpu_device, name, scene)
    free = [0, 1]
    constant_camera = np.array([False, True])
    bundle_adjust(state, free, constant, (), constant_camera, max_iterations=10)
    assert np.array_equal(state.params[1], scene["params"][1])
    assert np.array_equal(state.params[0, 2:], scene["params"][0, 2:])
    assert not np.array_equal(state.params[0, :2], scene["params"][0, :2])
    assert np.array_equal(state.rotations[:2], scene["rotations"][:2])


def test_points_only(gpu_device):
    name = "PINHOLE"
    scene = perturbed(name, 13)
    constant = np.ones(len(scene["rotations"]), bool)
    state = state_of(gpu_device, name, scene)
    summary = bundle_adjust(state, [], constant, max_iterations=50, function_tolerance=1e-8)
    best, _ = reference_adjust(name, scene, [], constant, (), max_iterations=100, function_tolerance=1e-14,
                               gradient_tolerance=1e-12)
    problem = reference_problem(name, scene, [], constant, ())
    points = state.read_points()
    cost, minimum = problem.evaluate((scene["rotations"], scene["translations"], scene["params"], points)), \
        problem.evaluate(best)
    assert summary["final_cost"] < summary["initial_cost"] and cost - minimum < 1e-5 * minimum
    tracks = np.bincount(scene["obs_point"], minlength=len(points))
    assert np.abs(points[tracks == 0] - scene["points"][tracks == 0]).max() < 1e-5
    assert np.abs(points - best[3])[tracks >= 3].max() < 1e-3


def test_iterative_solver_reaches_the_minimum(gpu_device):
    name = "OPENCV"
    scene = perturbed(name, 14)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    fixed = [(1, 0)]
    free = FREE[name]
    best, _ = reference_adjust(name, scene, free, constant, fixed, max_iterations=200, function_tolerance=1e-14,
                               gradient_tolerance=1e-10)
    problem = reference_problem(name, scene, free, constant, fixed)
    state = state_of(gpu_device, name, scene)
    summary = bundle_adjust(state, free, constant, fixed, max_iterations=100, solver="iterative")
    cost = problem.evaluate((state.rotations, state.translations, state.params, state.read_points()))
    # Inexact steps (eta 0.1) stall once their decrease is below the float32 cost's resolution.
    assert summary["cg_iterations"] > 0 and cost - problem.evaluate(best) < 1e-4 * problem.evaluate(best)


def _first_step(device, name, scene, free, constant, fixed, **options):
    state = state_of(device, name, scene)
    ba = BundleAdjustment(state, free, constant, fixed, None, Options(**options))
    ba._evaluate(ba.sets[0], state._points)
    delta_y, _ = ba._solve(ba.sets[0], 1e4)
    return delta_y, ba


@pytest.mark.parametrize("name", ["PINHOLE", "OPENCV"])
def test_implicit_step_matches_keystones_conjugate_gradients(gpu_device, name):
    scene = perturbed(name, 21)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    fixed, free = [(1, 0)], FREE[name]
    delta_y, ba = _first_step(gpu_device, name, scene, free, constant, fixed, solver="iterative")
    problem = reference_problem(name, scene, free, constant, fixed)
    values = (scene["rotations"], scene["translations"], scene["params"], scene["points"])
    system = problem.normal_equations(*problem.evaluate(values, True)[1:])
    expected, iterations = problem.pcg(system, 1e4)
    assert ba.implicit and abs(ba.last_cg - iterations) <= 1
    assert np.abs(delta_y - expected).max() < 1e-3 * np.abs(expected).max()


def test_large_system_paths_give_the_same_step(gpu_device, monkeypatch):
    """Grids split below D3D12's group limit and the global-memory substitution, forced small."""
    name = "OPENCV"
    scene = perturbed(name, 22)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    args = (name, scene, FREE[name], constant, [(1, 0)])
    plain, _ = _first_step(gpu_device, *args)
    monkeypatch.setattr(bundle, "MAX_GROUPS", 3)
    monkeypatch.setattr(bundle, "SHARED_SOLVE", 0)
    split, ba = _first_step(gpu_device, *args)
    assert not ba.implicit and ba.num_slots > 3
    np.testing.assert_allclose(split, plain, rtol=0, atol=1e-12 * np.abs(plain).max())


def test_above_direct_max_the_solve_is_implicit(gpu_device):
    name = "PINHOLE"
    scene = perturbed(name, 23)
    constant = np.zeros(len(scene["rotations"]), bool)
    constant[0] = True
    direct = bundle_adjust(state_of(gpu_device, name, scene), FREE[name], constant, [(1, 0)], max_iterations=100)
    summary = bundle_adjust(state_of(gpu_device, name, scene), FREE[name], constant, [(1, 0)], max_iterations=100,
                            direct_max=10)
    assert direct["cg_iterations"] == 0 and summary["cg_iterations"] > 0
    assert abs(summary["final_cost"] - direct["final_cost"]) < 1e-3 * direct["final_cost"]
