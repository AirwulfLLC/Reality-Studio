"""Studio's interface really reaches the picture: its draw data comes from another ImGui than SlangPy's own."""
from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from _gpu_testkit import BACKENDS

pytest.importorskip("imgui_bundle")


@pytest.fixture(params=BACKENDS)
def backend(request):
    return request.param


def _red_right_half(width: int, height: int) -> None:
    from imgui_bundle import imgui
    imgui.get_background_draw_list().add_rect_filled(
        imgui.ImVec2(width / 2, 0), imgui.ImVec2(width, height), imgui.IM_COL32(255, 0, 0, 255))


def _draw(ui, device, width: int, height: int, build=_red_right_half) -> np.ndarray:
    """One frame of what ``build`` draws, over black."""
    from slangpy.ui import imgui_bundle as bridge

    target = device.create_texture(
        type=spy.TextureType.texture_2d, format=spy.Format.rgba8_unorm, width=width, height=height,
        usage=spy.TextureUsage.render_target | spy.TextureUsage.shader_resource)
    ui._activate()
    bridge.begin_frame(width, height, 1 / 60)
    build(width, height)
    encoder = device.create_command_encoder()
    encoder.clear_texture_float(target, clear_value=spy.float4(0, 0, 0, 1))
    ui.render(target, encoder)
    device.submit_command_buffer(encoder.finish())
    device.wait_for_idle()
    return target.to_numpy()[..., :3]


def test_the_interface_is_drawn_and_follows_the_window_size(gpu_device) -> None:
    from engine.frontend.viewer.ui.studio import StudioUI
    ui = StudioUI(gpu_device, hub=False, actions=None, setup=None, rig=None, commands=None, settings=None)
    for width, height in ((128, 64), (128, 64), (200, 120), (64, 48)):
        image = _draw(ui, gpu_device, width, height)
        assert (image[4:-4, width // 2 + 4:-4, 0] > 200).all(), (width, height)
        assert (image[4:-4, 4:width // 2 - 4] == 0).all(), (width, height)


def test_the_page_behind_a_dialog_is_dimmed(gpu_device) -> None:
    from imgui_bundle import imgui

    from engine.frontend.viewer.ui.studio import StudioUI
    ui = StudioUI(gpu_device, hub=False, actions=None, setup=None, rig=None, commands=None, settings=None)

    def page(width: int, height: int, *, dialog: bool) -> None:
        imgui.get_background_draw_list().add_rect_filled(
            imgui.ImVec2(0, 0), imgui.ImVec2(width, height), imgui.IM_COL32(255, 255, 255, 255))
        if dialog:
            imgui.open_popup("dialog")
            if imgui.begin_popup_modal("dialog", None, imgui.WindowFlags_.always_auto_resize.value)[0]:
                imgui.text("Hello")
                imgui.end_popup()

    for _ in range(3):
        plain = _draw(ui, gpu_device, 400, 300, lambda w, h: page(w, h, dialog=False))
    for _ in range(60):     # the dimming fades in
        dimmed = _draw(ui, gpu_device, 400, 300, lambda w, h: page(w, h, dialog=True))
    assert (plain == 255).all()
    for corner in (dimmed[:20, :20], dimmed[:20, -20:], dimmed[-20:, :20], dimmed[-20:, -20:]):
        assert ((corner > 90) & (corner < 140)).all()      # 55 % black over white


def test_drawing_outside_the_window_stays_outside(gpu_device) -> None:
    from imgui_bundle import imgui

    from engine.frontend.viewer.ui.studio import StudioUI
    ui = StudioUI(gpu_device, hub=False, actions=None, setup=None, rig=None, commands=None, settings=None)

    def clipped(x0: int, y0: int, x1: int, y1: int):
        def build(width: int, height: int) -> None:
            draw = imgui.get_background_draw_list()
            draw.push_clip_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x1, y1), False)
            draw.add_rect_filled(imgui.ImVec2(-50, -50), imgui.ImVec2(width, height),
                                 imgui.IM_COL32(255, 0, 0, 255))
            draw.pop_clip_rect()
        return build

    assert not _draw(ui, gpu_device, 128, 64, clipped(-30, -30, -10, -10)).any()
    image = _draw(ui, gpu_device, 128, 64, clipped(-30, -30, 40, 20))
    assert (image[:20, :40, 0] > 200).all()
    assert not image[20:].any() and not image[:, 40:].any()
