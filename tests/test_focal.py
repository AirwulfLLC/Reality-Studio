"""The focal length of cameras that do not record it, and the groups of photos matches leave apart."""
import numpy as np
import pytest

from engine.sfm import focal as F
from engine.sfm import reference as ref


def _fundamentals(f, n=60, seed=0, level=False):
    """Fundamental matrices of random pairs of a camera of focal length ``f`` (centred points);
    ``level``: all looking the same way, as straight down."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        R = np.eye(3) if level else ref.so3_exp(rng.normal(0, 0.25, (1, 3)))[0]
        t = rng.normal(0, 1, 3) * ([1, 1, 0] if level else 1)
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        Ki = np.diag([1 / f, 1 / f, 1.0])
        out.append(Ki @ tx @ R @ Ki)
    return np.stack(out)


@pytest.mark.parametrize("f", [0.6, 0.73, 1.2, 2.5])
def test_the_focal_length_the_pairs_agree_on(f):
    found = _fundamentals(f)
    found[::4] = np.random.default_rng(1).normal(0, 1, (15, 3, 3))  # a quarter of them wrong
    assert F.vote(found) == pytest.approx(f, rel=0.01)


def test_no_focal_length_when_the_pairs_do_not_tell():
    assert F.vote(_fundamentals(0.8, level=True)) is None
    assert F.vote(np.random.default_rng(0).normal(0, 1, (60, 3, 3))) is None


def test_focal_length_from_matched_points():
    rng = np.random.default_rng(3)
    f, centre, points = 1470.0, np.array([1000.0, 562.0]), rng.uniform(-10, 10, (400, 3)) + [0, 0, 30]
    kp = []
    for _ in range(8):
        R = ref.so3_exp(rng.normal(0, 0.15, (1, 3)))[0]
        x = (points - rng.uniform(-6, 6, 3)) @ R.T
        kp.append(f * x[:, :2] / x[:, 2:] + centre + rng.normal(0, 0.3, (400, 2)))
    same = np.column_stack([np.arange(400)] * 2)
    pairs = [(i, j, same) for i in range(8) for j in range(i + 1, 8)]
    assert F.estimate(kp, pairs, np.ones(8, bool), centre, 2000.0) == pytest.approx(f, rel=0.03)
    assert F.estimate(kp, pairs[:5], np.ones(8, bool), centre, 2000.0) is None  # too few pairs


def test_groups_the_matches_leave_apart_are_paired():
    from engine.survey.retrieval import apart, between
    names = [f"p{k:02d}" for k in range(12)]
    groups = apart(names, [(names[k], names[k + 1]) for k in range(11) if k not in (6, 10)])
    assert [len(g) for g in groups] == [7, 4, 1]
    pairs = between(groups)
    assert len(pairs) == 7 * 4 + 7 + 4 and ("p00", "p11") in pairs and ("p00", "p01") not in pairs
    big = [[f"a{k:04d}" for k in range(900)], [f"b{k:04d}" for k in range(100)]]
    assert 1000 < len(between(big, 5000)) <= 5000
    assert not between([names])


def test_unclear_votes_count_when_every_quarter_of_the_pairs_agrees():
    good, rng = _fundamentals(0.65, n=200), np.random.default_rng(3)
    noisy = good + 0.05 * np.linalg.norm(good, axis=(1, 2), keepdims=True) * rng.normal(size=good.shape)
    assert F.vote(noisy) == pytest.approx(0.65, rel=0.12)
    assert F.vote(rng.normal(size=(200, 3, 3))) is None
