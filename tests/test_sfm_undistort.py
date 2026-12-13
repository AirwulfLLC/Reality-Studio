# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Undistortion without COLMAP: the same pinhole camera COLMAP's image_undistorter picks, and a
warp that samples each pixel where the lens put it."""
from __future__ import annotations

import cv2
import numpy as np

from engine.sfm import reference as ref
from engine.sfm.undistort import PINHOLE, Pinhole, remap_table, undistort_model, undistorted_camera
from engine.survey import colmap_io as io

# A Charlie lens (FULL_OPENCV, 2000 x 1500) and the camera COLMAP 4 undistorts it to at 1600 px.
LENS = (1390.9083057160935, 1392.8995686636463, 1007.0500641795204, 748.550730105943,
        0.1130078064193955, -0.19693739440205169, 1.2961564680561973e-06, 0.0004302266506475139,
        0.13412780446668277, 0.0, 0.0, 0.0)
COLMAP = (1600, 1200, 1148.324710601522, 1150.364406329233, 805.6400513436163, 598.8405840847544)


def test_the_camera_is_the_one_colmap_picks() -> None:
    cam = undistorted_camera("FULL_OPENCV", LENS, 2000, 1500, 1600)
    assert (cam.width, cam.height) == COLMAP[:2]
    assert np.allclose((cam.fx, cam.fy, cam.cx, cam.cy), COLMAP[2:], rtol=0, atol=1e-6)


def test_a_pinhole_camera_is_only_resized() -> None:
    cam = undistorted_camera("PINHOLE", (1000.0, 1000.0, 1000.0, 750.0), 2000, 1500, 1000)
    assert cam == Pinhole(2000, 1500, 1000.0, 1000.0, 1000.0, 750.0).rescale(1000, 750)
    assert undistorted_camera("PINHOLE", (1000.0, 1000.0, 1000.0, 750.0), 2000, 1500, 0).width == 2000


def test_every_pixel_samples_the_photo_where_the_lens_put_it() -> None:
    target = undistorted_camera("FULL_OPENCV", LENS, 2000, 1500, 1600)
    map_x, map_y = remap_table("FULL_OPENCV", LENS, target)
    rows, cols = np.meshgrid(np.arange(0, target.height, 97), np.arange(0, target.width, 89), indexing="ij")
    sampled = np.column_stack([map_x[rows, cols].ravel(), map_y[rows, cols].ravel()]) + 0.5
    normalised, ok = ref.undistort("FULL_OPENCV", np.repeat(np.array(LENS)[None], len(sampled), 0), sampled)
    expected = (np.column_stack([cols.ravel(), rows.ravel()]) + 0.5 - [target.cx, target.cy]) / [target.fx, target.fy]
    assert ok.all()
    assert np.abs(normalised - expected).max() < 1e-4
    # No blank pixels: every sample falls inside the photo.
    assert map_x.min() >= -0.5 and map_x.max() <= 2000 - 0.5
    assert map_y.min() >= -0.5 and map_y.max() <= 1500 - 0.5


def test_a_model_is_written_with_pinhole_cameras_and_its_photos(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(0)
    cv2.imwrite(str(images / "a.jpg"), rng.integers(0, 255, (150, 200, 3), dtype=np.uint8))
    small = tuple(p * 0.1 if i < 4 else p for i, p in enumerate(LENS))
    model = io.Model(names=["a.jpg"], image_ids=[1], rotations=np.eye(3)[None], centres=np.zeros((1, 3)),
                     camera_ids=[1], points=np.zeros((0, 3)), colours=np.zeros((0, 3), np.uint8),
                     cameras_bin=io.write_cameras([(1, 6, 200, 150, small)]))
    io.write_model(model, tmp_path / "sparse")
    seen = []
    undistort_model(tmp_path / "sparse", images, tmp_path / "out", 160, lambda k, n: seen.append((k, n)))
    out = io.read_model(tmp_path / "out" / "sparse")
    (_, kind, w, h, _), = io.read_cameras(out.cameras_bin)
    cam = undistorted_camera("FULL_OPENCV", small, 200, 150, 160)
    assert kind == PINHOLE and (w, h) == (cam.width, cam.height) and w == 160
    assert cv2.imread(str(tmp_path / "out" / "images" / "a.jpg")).shape == (h, w, 3)
    assert seen == [(1, 1)]
