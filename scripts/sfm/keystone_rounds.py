"""Keystone side of ``rounds_parity.py``; runs in Keystone's own Python (``.recon-tools/keystone``).

    python -P keystone_rounds.py <job.json> <out folder>

Aligns the job's photos with ``engine/survey/keystone_worker.py`` and writes the first group's
model (``model.npz``) and the time of each step and refinement function (``timings.json``)."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import keystone_sfm.gpu.refinement as refinement
import keystone_sfm.gpu.tracks as tracks

WORKER = Path(__file__).resolve().parents[2] / "src" / "engine" / "survey" / "keystone_worker.py"
FUNCTIONS = ("triangulate_images", "complete_tracks", "merge_tracks", "retriangulate", "filter_points",
             "filter_negative_depth", "bundle_adjust")


def timed(table: dict, name: str, fn):
    def wrapped(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        table[name] += time.perf_counter() - start
        return result
    return wrapped


def main(job_path: str, out: str, direct_max: int = 0) -> None:
    started = time.perf_counter()
    spec = importlib.util.spec_from_file_location("keystone_worker", WORKER)
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    steps, functions = defaultdict(float), defaultdict(float)
    for name in FUNCTIONS:
        setattr(refinement, name, timed(functions, name, getattr(refinement, name)))
    for name in FUNCTIONS[:5]:  # dense_points calls them from the tracks module.
        setattr(tracks, name, timed(functions, f"points:{name}", getattr(tracks, name)))
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    steps["start (imports, CUDA)"] = time.perf_counter() - started
    t = time.perf_counter()
    mem = w.Memory(float(job.get("memory_gb", 0.0)))
    if direct_max:  # direct_max_size = sqrt(total * fraction)
        w.bundle.DIRECT_MEMORY_FRACTION = direct_max ** 2 / torch.cuda.mem_get_info()[1]
    sv = w.Survey(job)
    steps["survey"] = time.perf_counter() - t
    calls = [0]
    refine = w.rounds.refine

    def refine_stage(*args):
        calls[0] += 1
        return timed(steps, "refine rough" if calls[0] == 1 else "refine fine", refine)(*args)

    w.rounds.refine = refine_stage
    w.build = timed(steps, "build scenes", w.build)
    adjusted = {}

    def adjust(*args, **kwargs):
        result = w.adjust(*args, **kwargs)
        adjusted.update(error=float(result[5]), observations=int(result[4].sum()))
        return result

    mem.adjust = timed(steps, "adjust", adjust)
    mem.dense_points = timed(steps, "points", mem.dense_points)
    w.S.colours = timed(steps, "colours", w.S.colours)
    model = w.S.run_group(sv, sv.groups[0], mem, job)
    steps["total"] = time.perf_counter() - started
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / "model.npz", **model)
    (Path(out) / "timings.json").write_text(json.dumps({"steps": steps, "functions": functions, "adjusted": adjusted,
                                                        "device": torch.cuda.get_device_name()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[4]) if sys.argv[3:4] == ["--direct-max"] else 0)
