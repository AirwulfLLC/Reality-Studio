"""The sky network's file: fetched at its first use into ``~/.aertak/models`` and checked."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import urllib.request
from collections.abc import Callable
from pathlib import Path

from aertak import config
from aertak.tools.base import Setting

NAME = "skywater_segformer_b2_fp16.onnx"
URL = f"https://huggingface.co/Realcat/skywater_seg/resolve/main/{NAME}"
SHA256 = "a4f518e6ace87b3ee473ea2578d00f0fb5f7bf8e4e6a3a49ae368c048c4e47c3"
LICENCE = ("The sky mask's network is fetched when first used; NVIDIA licenses the SegFormer it "
           "builds on for non-commercial use: turn the mask off otherwise.")
SETTING = Setting("mask_sky", "Mask out the sky", True,
                  about="Finds the sky in the photos (on any GPU, else the CPU) and leaves it out: moving "
                        "clouds neither mislead the alignment nor become floating splats. Thermal and "
                        "other grey photos are used whole. The first use downloads a 50 MB network.")


def path() -> Path:
    return config.HOME / "models" / NAME


def _digest(file: Path) -> str:
    with open(file, "rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def model(log: Callable[[str], None]) -> str:
    """The network's file; "" when it cannot be had, and the step goes on without masks."""
    if importlib.util.find_spec("onnxruntime") is None:
        log("the sky is not masked: ONNX Runtime is not installed")
        return ""
    file = path()
    if file.is_file():
        if _digest(file) == SHA256:
            return str(file)
        log("the sky network's file is damaged: downloading it again")
    part = file.with_name(f"{file.name}.{os.getpid()}.part")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        log("downloading the sky network (50 MB, once)")
        ask = urllib.request.Request(URL, headers={"User-Agent": "aertak"})
        with urllib.request.urlopen(ask, timeout=30) as answer, open(part, "wb") as out:
            while chunk := answer.read(1 << 20):
                out.write(chunk)
        if _digest(part) != SHA256:
            raise OSError("the download is not the expected file")
        config.swap(part, file)
    except OSError as error:
        log(f"the sky is not masked: its network could not be downloaded ({error})")
        return ""
    finally:
        part.unlink(missing_ok=True)
    return str(file)


def wanted(job) -> str:
    """The network's file for a step whose settings ask for it."""
    return model(job.log) if job.settings.get(SETTING.key, SETTING.default) else ""
