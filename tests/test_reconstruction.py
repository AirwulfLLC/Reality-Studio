# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The images -> scene pipeline's own logic: what a folder is, which pairs are matched, and the
cases it refuses or skips. The GPU stages are covered by the SfM tests."""
from __future__ import annotations

import pytest

from engine.frontend.reconstruction import pipeline as pl
from engine.frontend.reconstruction.progress import reconstruction_parser


def test_a_folder_of_images_is_images_and_a_sparse_model_is_colmap(tmp_path) -> None:
    assert pl.classify_dataset(tmp_path / "nope") == "unknown"
    (tmp_path / "images").mkdir()
    assert pl.classify_dataset(tmp_path) == "unknown"      # empty
    (tmp_path / "images" / "a.JPG").write_bytes(b"")
    assert pl.classify_dataset(tmp_path) == "images"       # case-insensitive
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        (sparse / name).write_text("")
    assert pl.classify_dataset(tmp_path) == "colmap"


def test_images_are_listed_relative_and_sorted(tmp_path) -> None:
    for name in ("b.jpg", "a.PNG", "sub/c.jpeg", "notes.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"")
    assert pl.list_images(tmp_path) == ["a.PNG", "b.jpg", "sub/c.jpeg"]


def test_exhaustive_matches_every_pair_and_sequential_the_next_ten() -> None:
    names = [f"{i:03d}.jpg" for i in range(25)]
    assert len(pl.pairs_for(names, "exhaustive")) == 25 * 24 // 2
    sequential = pl.pairs_for(names, "sequential")
    assert ("000.jpg", "010.jpg") in sequential and ("000.jpg", "011.jpg") not in sequential
    assert len(sequential) == sum(min(10, 24 - i) for i in range(25))


def test_photos_share_a_camera_by_folder_model_and_size(tmp_path) -> None:
    from PIL import Image
    (tmp_path / "x").mkdir()
    for name, size in (("a.jpg", (64, 48)), ("b.jpg", (64, 48)), ("c.jpg", (48, 64)),
                       ("x/d.jpg", (64, 48))):
        Image.new("RGB", size).save(tmp_path / name)
    keys = {n: pl.camera_key(tmp_path, n) for n in ("a.jpg", "b.jpg", "c.jpg", "x/d.jpg")}
    assert keys["a.jpg"] == keys["b.jpg"]
    assert len(set(keys.values())) == 3


def test_an_already_reconstructed_output_is_not_redone(tmp_path) -> None:
    out = tmp_path / "out"
    sparse = out / "sparse" / "0"
    sparse.mkdir(parents=True)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        (sparse / name).write_text("")
    assert pl.reconstruct(tmp_path / "missing", out) == out


def test_too_few_images_fail_before_touching_the_gpu(tmp_path, monkeypatch) -> None:
    from engine.sfm import gpu
    monkeypatch.setattr(gpu.Gpu, "create", lambda *_a: pytest.fail("opened the GPU"))
    (tmp_path / "images").mkdir()
    for name in ("a.jpg", "b.jpg"):
        (tmp_path / "images" / name).write_bytes(b"")
    lines: list[str] = []
    assert pl.reconstruct(tmp_path, tmp_path / "out", progress=lines.append) is None
    assert any("at least 3" in line for line in lines)


def test_the_progress_bar_follows_the_stage_lines_and_counters() -> None:
    parser = reconstruction_parser()
    parser.feed("[stage] features")
    low = parser.progress.fraction
    parser.feed("[50/100]")
    mid = parser.progress.fraction
    parser.feed("[stage] mapping")
    assert low < mid < parser.progress.fraction
    assert parser.progress.label == "placing the cameras"


def test_the_looks_are_the_centres_on_their_two_main_axes() -> None:
    import numpy as np
    rng = np.random.default_rng(0)
    centres = np.c_[rng.normal(size=(50, 2)) * [10.0, 3.0], rng.normal(size=50) * 0.01]
    looks = pl._looks(centres)
    assert looks.shape == (50, 2)
    assert np.isclose(np.linalg.norm(looks), np.linalg.norm(centres - centres.mean(0)), rtol=1e-3)

