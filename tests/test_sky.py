"""The sky mask: its guards, where it applies, and that the losses leave the sky empty."""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pytest

from engine.data import sky
from engine.data.dataset import Camera, build_projection_matrix


def camera(pitch: float, roll: float = 0.0, size=(120, 80)) -> Camera:
    """A z-up photo looking north, ``pitch`` degrees up, turned by ``roll``."""
    p, r = np.radians([pitch, roll])
    forward = np.array([0, np.cos(p), np.sin(p)])
    right, down = np.array([1.0, 0, 0]), np.array([0, np.sin(p), -np.cos(p)])
    view = np.eye(4)
    view[:3, :3] = [np.cos(r) * right + np.sin(r) * down, -np.sin(r) * right + np.cos(r) * down, forward]
    return Camera(view_matrix=view.astype(np.float32), proj_matrix=build_projection_matrix(np.radians(60), size[0] / size[1], 0.1, 100),
                  image_size=size)


class Network:
    """Stands in for the ONNX session: blue is sky."""

    def __init__(self):
        self.seen = []

    def run(self, _, feed):
        x = feed["input"]
        self.seen.append(x[0])
        rgb = x[0] * sky.STD[:, None, None] + sky.MEAN[:, None, None]
        blue = rgb[2] > rgb[0] + 0.2
        out = np.zeros((1, 4, *blue.shape), np.float32)
        out[0, sky.SKY] = np.where(blue, 5, -5)
        return [out]


def finder() -> sky.SkyFinder:
    f = sky.SkyFinder("")
    f._session = Network()
    return f


def photo(width=120, height=80, horizon=40) -> np.ndarray:
    rgb = np.full((height, width, 3), (150, 110, 60), np.uint8)
    rgb[:horizon] = (90, 140, 230)
    return rgb


def test_only_what_looks_above_the_horizon_can_be_sky():
    level = sky.above_horizon(camera(0), (0, 0, 1))
    assert level[: sky.SIDE // 2].all() and not level[int(sky.SIDE * 0.6):].any()
    assert not sky.above_horizon(camera(-60), (0, 0, 1)).any()
    assert sky.above_horizon(camera(50), (0, 0, 1)).all()


@pytest.mark.parametrize("roll, turns", [(0, 0), (90, 3), (180, 2), (270, 1)])
def test_a_turned_photo_is_put_upright_for_the_network(roll, turns):
    cam = camera(0, roll)
    assert sky.quarter_turns(cam, (0, 0, 1)) == turns
    # Seen upright by the camera, the part above the horizon is the top.
    upright = np.rot90(sky.above_horizon(cam, (0, 0, 1)), turns)
    assert upright[:100].all() and not upright[-100:].any()


def test_the_sky_comes_back_in_the_photos_own_orientation():
    f = finder()
    lying = np.rot90(photo(80, 120, 60), -1)
    mask = f.find(lying, turns=1)
    assert f._session.seen[0][2, :150].mean() > f._session.seen[0][2, -150:].mean()  # Blue on top.
    assert (mask > 0)[:, -150:].all() and not (mask > 0)[:, :150].any()


def test_grey_photos_and_enclosed_or_tiny_patches_are_no_sky():
    f = finder()
    grey = np.repeat(photo().mean(axis=2, keepdims=True).astype(np.uint8), 3, axis=2)
    assert f.find(grey) is None and not f._session.seen
    pool = photo(horizon=0)
    pool[30:50, 40:80] = (90, 140, 230)
    assert f.find(pool) is None
    assert f.find(photo(horizon=0)) is None
    assert f.find(photo(horizon=80)) is None  # All sky: a mistake.
    assert f.find(photo(), allowed=np.zeros((sky.SIDE, sky.SIDE), bool)) is None


def test_the_alpha_marks_sky_a_band_to_ignore_and_the_rest():
    alpha = sky.into_alpha(finder().find(photo(1200, 800, 400)), 1200, 800)
    assert (alpha[:380] == sky.SKY_ALPHA).all() and (alpha[405:] == 255).all()
    assert (alpha[390:401] == sky.IGNORED).any()


def test_points_in_the_sky():
    mask = finder().find(photo())
    assert sky.at_points(mask, [5, 119.9, 60], [5, 10, 70], 120, 80).tolist() == [True, True, False]
    assert not sky.at_points(None, np.zeros(3), np.zeros(3), 120, 80).any()


def test_training_masks_are_found_once_and_a_failing_network_only_means_no_masks(tmp_path):
    f = finder()
    for _ in range(2):
        targets = sky.SkyTargets(f, tmp_path)
        assert targets.alpha("a/1.jpg", photo(), camera(0)) is not None
        assert targets.alpha("2.jpg", photo(horizon=0), camera(0)) is None
        assert (targets.found, targets.photos) == (1, 2)
    assert len(f._session.seen) == 2

    class Broken:
        def run(self, *_):
            raise RuntimeError("no")
    f._session = Broken()
    assert sky.SkyTargets(f, tmp_path).alpha("3.jpg", photo(), camera(0)) is None
    assert not (tmp_path / "3.jpg.sky.png").exists()


def test_a_steep_photo_is_not_even_read(tmp_path):
    assert finder().of_file(tmp_path / "missing.jpg", pitch=-90.0) is None


def test_the_network_is_fetched_once_and_checked(tmp_path, monkeypatch):
    from aertak import config
    from aertak import sky as fetch
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(fetch.importlib.util, "find_spec", lambda name: object())
    asked, log = [], []

    def answer(data):
        return lambda *a, **k: asked.append(1) or io.BytesIO(data)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", answer(b"something else"))
    assert fetch.model(log.append) == "" and "not the expected file" in log[-1]
    assert not list((tmp_path / "models").iterdir())
    monkeypatch.setattr(fetch, "SHA256", hashlib.sha256(b"network").hexdigest())
    monkeypatch.setattr(fetch.urllib.request, "urlopen", answer(b"network"))
    assert fetch.model(log.append) == fetch.model(log.append) == str(fetch.path())
    assert len(asked) == 2


def test_the_mask_is_on_by_default_and_can_be_turned_off(monkeypatch):
    from types import SimpleNamespace

    from aertak import sky as fetch
    from aertak.tools import tool
    for name in ("gps", "global", "perfgs", "refine"):
        assert next(s for s in tool(name).settings if s.key == "mask_sky").default is True
    monkeypatch.setattr(fetch, "model", lambda log: "file")
    assert fetch.wanted(SimpleNamespace(settings={}, log=print)) == "file"
    assert fetch.wanted(SimpleNamespace(settings={"mask_sky": False}, log=print)) == ""


def _draw(device, target, ssim):
    """The rendered image and the loss gradient of one broad splat against ``target``."""
    from _pipeline_testkit import TestPipeline
    from engine.config.config import LossConfig
    from engine.data.dataset import simple_camera
    size = len(target)
    pipe = TestPipeline(device=device, width=size, height=size, max_splats=16,
                        loss_config=LossConfig(ssim_weight=ssim, alpha_weight=0.0))
    pipe.set_primitive_from_numpy(
        means=np.array([[0, 0, 3]], np.float32), log_scales=np.log(np.full((1, 3), 0.9, np.float32)),
        rot_quats=np.array([[1, 0, 0, 0]], np.float32), opacities=np.array([0.8], np.float32),
        color_logits=np.array([[1.0, -1.0, 0.3]], np.float32))
    pipe.targets.select(pipe.targets.upload(target))
    pipe.forward_and_loss(simple_camera(width=size, height=size, eye=(0, 0, 0), target=(0, 0, 1), up=(0, 1, 0)))
    device.wait_for_idle()
    return pipe.buffers.raster.output_image.to_numpy(), pipe.buffers.loss.image_gradient.to_numpy()


@pytest.mark.gpu
@pytest.mark.parametrize("ssim", [0.0, 0.2])
def test_the_losses_empty_the_sky_and_learn_the_rest(gpu_device, ssim):
    target = np.random.default_rng(0).integers(40, 200, (64, 64, 4)).astype(np.uint8)
    target[..., 3] = 255
    target[:20, :, 3], target[20:24, :, 3] = sky.SKY_ALPHA, sky.IGNORED
    out, grad = _draw(gpu_device, target, ssim)
    drawn = out[..., 3] > 0
    assert drawn[10:20].any()
    assert (grad[:24, :, :3] == 0).all() and (grad[20:, :, 3] == 0).all()
    assert (grad[:20, :, 3][drawn[:20]] > 0).all()
    assert (np.abs(grad[24:, :, :3]).sum(axis=2) > 0).mean() > 0.99
    # What the sky looks like does not reach the pixels beside it.
    target[:24, :, :3] = 255 - target[:24, :, :3]
    np.testing.assert_array_equal(_draw(gpu_device, target, ssim)[1], grad)
