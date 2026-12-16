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


def _draw(ui, device, width: int, height: int) -> np.ndarray:
    """One frame with a red rectangle over the right half."""
    from imgui_bundle import imgui
    from slangpy.ui import imgui_bundle as bridge

    target = device.create_texture(
        type=spy.TextureType.texture_2d, format=spy.Format.rgba8_unorm, width=width, height=height,
        usage=spy.TextureUsage.render_target | spy.TextureUsage.shader_resource)
    ui._activate()
    bridge.begin_frame(width, height, 1 / 60)
    imgui.get_background_draw_list().add_rect_filled(
        imgui.ImVec2(width / 2, 0), imgui.ImVec2(width, height), imgui.IM_COL32(255, 0, 0, 255))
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
