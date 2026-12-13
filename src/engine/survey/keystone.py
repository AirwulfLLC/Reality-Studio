# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone (github.com/sithu31296/keystone, MIT) as the survey's aligner: the photos' GPS and
gimbal angles give a rough start, and a GPU adjustment over COLMAP's matches does the rest.

The adjustment runs in process in Slang (:mod:`engine.survey.keystone_slang`), on Vulkan or
D3D12. Groups too large for its dense solve go to Keystone's own PyTorch worker when that is
installed in ``.recon-tools/keystone`` (``python -m engine.survey.keystone``)."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from engine.survey import colmap_io as io
from engine.survey.photos import Photo

ENV = Path(__file__).resolve().parents[3] / ".recon-tools" / "keystone"
WORKER = Path(__file__).with_name("keystone_worker.py")
CHUNK_PHOTOS = 1000
MAX_ERROR = 2.0
OPENCV, FULL_OPENCV = 4, 6
LOGGED = r"(adjust|chunk|not enough|[\d,]+ (photos|points))"


class KeystoneError(RuntimeError):
    pass


def python() -> Path | None:
    """Keystone's Python, or None when it is not installed."""
    exe = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    return exe if exe.is_file() else None


def can_start(photos: list[Photo]) -> bool:
    """Whether every photo says where it was and which way it looked."""
    return all(p.yaw is not None and p.pitch is not None for p in photos)


def start_poses(photos: list[Photo], zone: int) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera rotations and centres from each photo's GPS and gimbal. Yaw counts from
    true north and the site frame from grid north: the difference is the convergence."""
    rots, centres = [], []
    for p in photos:
        grid = math.degrees(math.atan(math.tan(math.radians(p.lon - (zone * 6 - 183)))
                                      * math.sin(math.radians(p.lat))))
        a, e = math.radians(p.yaw - grid), math.radians(p.pitch)
        z = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        x = np.array([math.cos(a), -math.sin(a), 0.0])
        if p.roll is not None and abs(p.roll) > 90.0:
            x = -x
        rots.append(np.stack([x, np.cross(z, x), z]))
        centres.append(p.xyz)
    return np.array(rots), np.array(centres, dtype=float)


class Keystone:
    def __init__(self, work: Path, images: Path, database: Path, log: Callable[[str], None],
                 chunk_photos: int = CHUNK_PHOTOS, memory_gb: float = 0.0, backend: str = "vulkan") -> None:
        self.work, self.images, self.database, self.log = Path(work), Path(images), Path(database), log
        self.chunk_photos, self.memory_gb, self.backend = chunk_photos, memory_gb, backend
        self.proc: subprocess.Popen | None = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def refine(self, names: list[str], rotations, centres, looks, sparse: Path) -> None:
        """Adjust the photos from these poses; one COLMAP model per separate site in ``sparse``,
        the biggest first."""
        self._stop.clear()
        out = self.work / "keystone"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        np.savez(out / "start.npz", names=np.array(names), rotations=rotations, centres=centres,
                 looks=looks)
        job = {"start": str(out / "start.npz"), "database": str(self.database),
               "images": str(self.images), "out": str(out / "models"),
               "chunk_photos": self.chunk_photos, "memory_gb": self.memory_gb}
        try:
            models = self._slang(job)
        except NotImplementedError as error:
            if python() is None:
                raise KeystoneError(str(error)) from None
            self.log(f"{error}: adjusting with Keystone's PyTorch worker")
            models = self._worker(job, out)
        ids = {n: i + 1 for i, n in enumerate(names)}
        shutil.rmtree(sparse, ignore_errors=True)
        for k, z in enumerate(models):
            error = float(z["error"])
            if not error <= MAX_ERROR:
                raise KeystoneError(f"the photos do not fit together ({error:.1f} px)")
            cams = [(c + 1, FULL_OPENCV if len(p) == 12 else OPENCV, w, h, tuple(p)) for c, (p, (w, h))
                    in enumerate(zip(np.asarray(z["params"]).tolist(), np.asarray(z["sizes"]).tolist()))]
            got = [str(n) for n in z["names"]]
            io.write_model(io.Model(names=got, image_ids=[ids[n] for n in got],
                                    camera_ids=[int(c) + 1 for c in z["camera"]],
                                    rotations=z["rotations"], centres=z["centres"],
                                    points=z["points"], colours=z["colours"],
                                    cameras_bin=io.write_cameras(cams)), sparse / str(k))
        shutil.rmtree(out, ignore_errors=True)

    def _slang(self, job: dict) -> list[dict]:
        from engine.survey import keystone_slang
        with (self.work / "keystone.log").open("a", encoding="utf-8") as f:
            def say(line: str) -> None:
                f.write(line + "\n")
                f.flush()
                if re.match(LOGGED, line):
                    self.log(line)

            return keystone_slang.run(job, say, self.backend, self._stop.is_set)

    def _worker(self, job: dict, out: Path) -> list[dict]:
        path = out / "job.json"
        path.write_text(json.dumps(job), encoding="utf-8")
        self._run([str(python()), "-P", "-X", "utf8", str(WORKER), str(path)])
        models = []
        for file in sorted((out / "models").glob("model_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
            with np.load(file) as z:
                models.append({k: z[k] for k in z.files})
        return models

    def _run(self, command: list[str]) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", creationflags=flags)
        last = ""
        with (self.work / "keystone.log").open("a", encoding="utf-8") as f:
            for line in self.proc.stdout:
                f.write(line)
                last = line.strip() or last
                if re.match(LOGGED, line):
                    self.log(line.strip())
        code = self.proc.wait()
        self.proc = None
        if code != 0:
            raise KeystoneError(last or f"exit {code}")


def install() -> None:
    """Keystone and the PyTorch it needs, in an environment of their own."""
    ENV.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "venv", str(ENV)], check=True)
    pip = [str(python()), "-m", "pip", "install"]
    subprocess.run([*pip, "torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"],
                   check=True)
    subprocess.run([*pip, "numpy>=2", "scipy", "h5py", "pillow", "PyYAML", "opencv-python",
                    "pycolmap>=4.2", "poselib>=2.0.5"], check=True)
    subprocess.run([*pip, "--no-deps", "keystone_sfm==0.2.1"], check=True)


if __name__ == "__main__":
    install()
