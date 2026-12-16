# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer keeps going when the window's image cannot be acquired or shown."""
from __future__ import annotations

from engine.frontend.viewer.viewer import WindowImage


class _Window:
    def __init__(self, failures=0, unshown=0):
        self.failures, self.resets, self.reports, self.now = failures, 0, 0, 0.0
        self.unshown, self.shown = unshown, 0

    def acquire(self):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("SLANG_FAIL")
        return "image"

    def present(self):
        if self.unshown:
            self.unshown -= 1
            raise RuntimeError("VK_ERROR_OUT_OF_DATE_KHR")
        self.shown += 1

    def image(self):
        def reset():
            self.resets += 1

        def report(_error):
            self.reports += 1
        return WindowImage(self.acquire, self.present, reset, report, lambda: self.now)


def test_a_lost_image_skips_a_frame_and_resets_the_surface():
    window = _Window(failures=1)
    image = window.image()
    assert image.acquire() is None
    assert image.acquire() == "image"
    assert (window.resets, window.reports) == (1, 0)
    assert image.acquire() == "image" and window.resets == 1


def test_a_lasting_loss_is_reported_but_never_stops_the_viewer():
    window = _Window(failures=1000)
    image = window.image()
    for _ in range(100):
        assert image.acquire() is None
        window.now += 0.1
    assert window.reports == 1
    window.failures = 0
    window.now += 1.0
    assert image.acquire() == "image"


def test_a_resize_while_a_frame_is_drawn_resets_the_surface_without_a_report():
    window = _Window(unshown=1)
    image = window.image()
    assert image.acquire() == "image"
    image.present()
    assert (window.resets, window.shown) == (0, 0)
    assert image.acquire() == "image" and window.resets == 1
    image.present()
    assert image.acquire() == "image"
    assert (window.resets, window.shown, window.reports) == (1, 1, 0)


def test_frames_that_never_show_are_reported_once():
    window = _Window(unshown=100)
    image = window.image()
    for _ in range(100):
        assert image.acquire() == "image"
        image.present()
        window.now += 0.1
    assert window.reports == 1
    assert image.acquire() == "image"
    image.present()
    assert window.shown == 1
