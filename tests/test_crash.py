"""The crash window's explanations, the GPU choice, where an installed copy writes, and photo formats."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_describe_native_and_python_failures() -> None:
    from aertak import crash
    trace = 'File "C:\\x\\src\\engine\\backend\\compute\\gpu.py", line 71 in finish'
    what, advice, gpu = crash.describe(0xC0000005, trace)
    assert "access violation" in what and gpu and "graphics" in advice
    assert crash.describe(-1073741819, "")[2]  # the same code as a signed int
    what, _, gpu = crash.describe(1, "Traceback (most recent call last):\n  x\nValueError: no geotagged photos\n")
    assert what == "ValueError: no geotagged photos" and not gpu
    assert crash.describe(1, "[10:00:00] [error] Application failed: RuntimeError: boom\n")[0].endswith("boom")
    assert "memory" in crash.describe(1, "MemoryError: x\n")[0]
    assert crash.code_text(0xC0000005) == "0xC0000005" and crash.code_text(1) == "1"


def test_find_log_prefers_the_unclean_session(tmp_path, monkeypatch) -> None:
    from aertak import config, crash
    monkeypatch.setattr(config, "work_dir", lambda: tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    assert crash.find_log() is None
    old, new = logs / "aertak_1.log", logs / "aertak_2.log"
    old.write_text("old")
    new.write_text("new")
    (logs / "session.running").write_text(json.dumps({"log": str(old)}))
    assert crash.find_log() == old
    (logs / "session.running").unlink()
    assert crash.find_log() in (old, new)


def test_installed_copy_works_in_the_settings_folder(tmp_path, monkeypatch) -> None:
    from aertak import config
    monkeypatch.setattr(config, "ROOT", tmp_path / "app")
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    (tmp_path / "app").mkdir()
    assert config.work_dir() == tmp_path / "app"
    (tmp_path / "app" / "Uninstall.exe").write_bytes(b"")
    assert config.work_dir() == tmp_path / "home" and (tmp_path / "home").is_dir()


def test_pick_adapter_prefers_named_then_dedicated(monkeypatch) -> None:
    from engine.backend.compute import device

    def adapter(name, vendor, luid):
        return SimpleNamespace(name=name, vendor_id=vendor, luid=[luid] + [0] * 15)
    found = [adapter("Microsoft Basic Render Driver", 0x1414, 1), adapter("Intel(R) UHD Graphics", 0x8086, 2),
             adapter("NVIDIA GeForce RTX 3060 Laptop GPU", 0x10DE, 3)]
    monkeypatch.setattr(device.spy.Device, "enumerate_adapters", staticmethod(lambda _t: found))
    monkeypatch.delenv(device.GPU_ENV, raising=False)
    assert device.pick_adapter("d3d12")[0] == 3
    assert [a.name for a in device.adapters("d3d12")] == [found[1].name, found[2].name]
    monkeypatch.setenv(device.GPU_ENV, "Intel(R) UHD Graphics")
    assert device.pick_adapter("d3d12")[0] == 2
    monkeypatch.setenv(device.GPU_ENV, "Gone")
    assert device.pick_adapter("d3d12")[0] == 3
    monkeypatch.setattr(device.spy.Device, "enumerate_adapters", staticmethod(lambda _t: found[:1]))
    assert device.pick_adapter("d3d12") is None


@pytest.mark.parametrize("fmt, suffix", [("PNG", ".png"), ("TIFF", ".tif"), ("WEBP", ".webp")])
def test_photos_in_other_formats_keep_their_gps(tmp_path, fmt, suffix) -> None:
    from PIL import Image

    from engine.survey.photos import list_photos, read_photo
    from engine.survey.shrink import shrink
    exif = Image.Exif()
    exif[272] = "M4T"
    gps = exif.get_ifd(0x8825)
    gps.update({1: "N", 2: (44.0, 41.0, 28.0), 3: "E", 4: (10.0, 50.0, 22.0), 6: 184.5})
    src = tmp_path / "in" / f"shot{suffix}"
    src.parent.mkdir()
    Image.fromarray(np.full((300, 400, 3), 90, np.uint8)).save(src, fmt, exif=exif.tobytes())
    assert list_photos(tmp_path / "in") == [src]
    original = read_photo(src)
    assert original is not None and abs(original.lat - 44.6911) < 1e-3 and original.alt == pytest.approx(184.5)
    small = tmp_path / "out" / src.name
    shrink((str(src), str(small), 200))
    copy = read_photo(small)
    assert copy is not None and (copy.width, copy.height) == (200, 150)
    assert copy.lat == pytest.approx(original.lat) and copy.camera.split("|")[1] == "M4T"


def test_log_names(tmp_path) -> None:
    from engine.frontend.reporting import crash_log
    session = crash_log.begin_session(tmp_path)
    assert session.log.name.startswith("aertak_") and Path(session.log).parent == tmp_path
    crash_log.note("[diagnostics] GPU: Test (D3D12)")
    assert "GPU: Test" in session.log.read_text(encoding="utf-8")
    crash_log.end_session(tmp_path)


def test_gpu_check_uses_the_first_api_that_works_and_remembers_it(tmp_path, monkeypatch) -> None:
    from aertak import config, gpucheck
    monkeypatch.setattr(config, "HOME", tmp_path)
    # Two APIs are needed to tell the choice logic; macOS genuinely has only one.
    monkeypatch.setattr(gpucheck, "ORDER", ("vulkan", "d3d12"))
    tried = []

    def probe(api):
        tried.append(api)
        return {"ok": api == "d3d12", **({} if api == "d3d12" else {"error": "exit code 0xC0000005"})}
    monkeypatch.setattr(gpucheck, "probe", probe)
    assert gpucheck.check()["api"] == "d3d12" and config.gpu_api() == "d3d12"
    assert gpucheck.check()["api"] == "d3d12" and len(tried) == 2  # remembered
    gpucheck.failed("d3d12", "Studio stopped with 0xC0000005")
    assert gpucheck.cached()["api"] == "" and "0xC0000005" in gpucheck.summary(gpucheck.cached())
    monkeypatch.setattr(gpucheck, "_driver", lambda: "a newer driver")
    assert gpucheck.cached() is None and gpucheck.check()["api"] == "d3d12" and len(tried) == 4


def test_gpu_check_survives_a_crashing_driver(tmp_path, monkeypatch) -> None:
    import subprocess
    import sys

    from aertak import config, gpucheck
    monkeypatch.setattr(config, "HOME", tmp_path)
    run = subprocess.run
    # A hard crash (a null read): like a driver crash, nothing in the process can catch it.
    crash = [sys.executable, "-c", "import ctypes; ctypes.string_at(0)"]
    monkeypatch.setattr(gpucheck.subprocess, "run", lambda _args, **kw: run(crash, **kw))
    found = gpucheck.probe("vulkan")
    assert not found["ok"] and "exit code" in found["error"]


def test_the_mac_app_tells_a_crash_from_a_normal_end(tmp_path, monkeypatch) -> None:
    from aertak import config, crash
    monkeypatch.setattr(config, "work_dir", lambda: tmp_path)
    (tmp_path / "logs").mkdir()
    marker, output = tmp_path / "logs" / "session.running", tmp_path / "studio.log"
    output.write_text("[diagnostics] GPU: Apple M5 (Metal)\n[error] one step failed\n")
    assert not crash.stopped(42, output)                            # It ended cleanly, whatever it printed before.
    marker.write_text(json.dumps({"log": "x", "pid": 42}))
    assert crash.stopped(42, output)
    assert not crash.stopped(43, output)                            # Another Studio, which still runs.
    marker.unlink()
    output.write_text("Traceback (most recent call last):\n  x\nImportError: no slangpy\n")
    assert crash.stopped(42, output)                                # It never got as far as a session.
