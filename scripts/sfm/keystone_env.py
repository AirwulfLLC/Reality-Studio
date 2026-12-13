# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone's own environment (PyTorch, CUDA), only for the reference runs of the parity
scripts here: ``python scripts/sfm/keystone_env.py`` installs it in ``.recon-tools/keystone``."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ENV = Path(__file__).resolve().parents[2] / ".recon-tools" / "keystone"


def python() -> Path | None:
    """Keystone's Python, or None when it is not installed."""
    exe = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return exe if exe.is_file() else None


def install() -> None:
    ENV.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    pip = [str(python()), "-m", "pip", "install"]
    subprocess.run([*pip, "torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"], check=True)
    subprocess.run([*pip, "numpy>=2", "scipy", "h5py", "pillow", "PyYAML", "opencv-python", "pycolmap>=4.2",
                    "poselib>=2.0.5"], check=True)
    subprocess.run([*pip, "--no-deps", "keystone_sfm==0.2.1"], check=True)


if __name__ == "__main__":
    install()
