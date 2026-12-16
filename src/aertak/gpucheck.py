"""Which graphics API works on this PC's GPU, found before the first start instead of after a crash.

Each API draws a small test model off screen in a process of its own, so a driver that crashes takes
only that process down. The first that works, Vulkan then Direct3D 12, is remembered per GPU in
``~/.aertak/gpu.json`` and used while the ``gpu_api`` setting is ``auto``.

    python -m aertak.gpucheck <vulkan | d3d12>    one API: prints what it found as JSON"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from aertak import __version__, config

ORDER = ("metal",) if sys.platform == "darwin" else (("vulkan", "d3d12") if os.name == "nt" else ("vulkan",))
NAMES = {"vulkan": "Vulkan", "d3d12": "Direct3D 12", "metal": "Metal"}
TIMEOUT_S = 180.0
_lock = threading.Lock()


def _file():
    return config.HOME / "gpu.json"


def _key() -> str:
    """Changes with the GPU chosen, this version of the app and its graphics driver."""
    return "|".join([__version__, str(config.settings().get("gpu") or ""), _driver()])


def _driver() -> str:
    """The display drivers' versions, read from Windows' list of display adapters."""
    if os.name != "nt":
        return ""
    import winreg
    found = []
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as key:
            for i in range(winreg.QueryInfoKey(key)[0]):
                name = winreg.EnumKey(key, i)
                if not name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(key, name) as one:
                        found.append(f"{winreg.QueryValueEx(one, 'DriverDesc')[0]} "
                                     f"{winreg.QueryValueEx(one, 'DriverVersion')[0]}")
                except OSError:
                    continue
    except OSError:
        return ""
    return ";".join(sorted(found))


def probe(api: str) -> dict:
    """Run the check for ``api`` in its own process."""
    started = time.perf_counter()
    gpu = config.settings().get("gpu")
    env = {**os.environ, **({"AERTAK_GPU": str(gpu)} if gpu else {})}
    try:
        done = subprocess.run([sys.executable, "-m", "aertak.gpucheck", api], capture_output=True, text=True,
                              timeout=TIMEOUT_S, cwd=str(config.work_dir()), env=env,
                              creationflags=0x08000000 if os.name == "nt" else 0)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"no answer in {TIMEOUT_S:.0f} s"}
    except OSError as error:
        return {"ok": False, "error": str(error)}
    lines = done.stdout.strip().splitlines()
    try:
        found = json.loads(lines[-1]) if done.returncode == 0 and lines else None
    except ValueError:
        found = None
    if found is None:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or [""]
        found = {"ok": False, "error": f"exit code 0x{done.returncode & 0xFFFFFFFF:08X} {tail[0]}".strip()}
    found["seconds"] = round(time.perf_counter() - started, 1)
    return found


def cached() -> dict | None:
    """The last check, if it still holds for this GPU, app and driver."""
    known = config.read_json(_file()) or {}
    return known if known.get("key") == _key() and all(a in known for a in ORDER) else None


def summary(found: dict) -> str:
    """Why no API works, in one line."""
    return "; ".join(f"{NAMES[a]}: {found.get(a, {}).get('error', 'not tried')}" for a in ORDER)


def check(force: bool = False) -> dict:
    """What works, from ``gpu.json`` or found now (both APIs at once)."""
    with _lock:
        known = cached()
        if not force and known is not None:
            return known
        key = _key()
        with ThreadPoolExecutor(len(ORDER)) as pool:
            found = dict(zip(ORDER, pool.map(probe, ORDER)))
        result = {"key": key, **found, "api": next((a for a in ORDER if found[a]["ok"]), "")}
        config.write_json(_file(), result)
        return result


def failed(api: str, why: str) -> None:
    """``api`` crashed in use: the automatic choice moves to another that passed."""
    with _lock:
        known = config.read_json(_file()) or {}
        if known.get("key") != _key():
            return
        known[api] = {**known.get(api, {}), "ok": False, "error": why}
        known["api"] = next((a for a in ORDER if known.get(a, {}).get("ok")), "")
        config.write_json(_file(), known)


def chosen() -> str:
    """The API to run on while the setting is ``auto``; Vulkan when none passed (the error then says why)."""
    return check().get("api") or ORDER[0]


def _run(api: str) -> dict:
    """In this process: draw a small model off screen and read it back."""
    import numpy as np

    from engine.backend.compute.device import create_device
    from engine.data.dataset import simple_camera
    from engine.frontend.viewer.viewer import Viewer
    device = create_device(api)
    info = device.info
    xs = np.linspace(-1.5, 1.5, 24, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs)
    n = gx.size
    model = dict(means=np.c_[gx.ravel(), gy.ravel(), np.full(n, 4.0, np.float32)].astype(np.float32),
                 log_scales=np.log(np.full((n, 3), 0.08, np.float32)),
                 rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                 opacities=np.full(n, 0.9, np.float32), color_logits=np.ones((n, 3), np.float32),
                 features_rest=None)
    viewer = Viewer(device, width=64, height=64, max_splats=n)
    viewer.show_model(model)
    image = viewer.render_image(simple_camera(64, 64, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0)), 64, 64)
    device.wait_for_idle()
    if image is None or not np.isfinite(image).all() or image.max() < 0.1:
        return {"ok": False, "gpu": info.adapter_name, "error": "the test picture came out wrong"}
    return {"ok": True, "gpu": info.adapter_name}


def main() -> None:
    api = sys.argv[1] if len(sys.argv) > 1 else "vulkan"
    try:
        found = _run(api)
    except Exception as error:  # noqa: BLE001 - reported to the parent, which tries the other API
        found = {"ok": False, "error": f"{type(error).__name__}: {error}"[:300]}
    print(json.dumps(found), flush=True)


if __name__ == "__main__":
    main()
