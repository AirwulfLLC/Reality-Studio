"""Keystone's alignment in Slang (``engine.sfm.align``) against Keystone's worker.

    python scripts/sfm/rounds_parity.py <photos folder> <output folder> [--backends vulkan,d3d12]

Prepares the photos as ``keystone_parity.py`` does (reusing ``<output>/_survey``), aligns them
with Keystone's worker in its own Python (``keystone_rounds.py``) and with the Slang path on each
backend, twice in one process (cold: device, shaders and pipelines included; warm: again on the
same device), and compares the models: photos, reprojection errors, camera centres and
rotations, intrinsics, points. Writes ``rounds_parity.json`` and ``rounds_parity.md`` to
``<output>/rounds``."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from engine.sfm import refine as R
from engine.sfm.tracks import Tracks
from engine.sfm import align as KS
from engine.sfm.gpu import Gpu
from engine.sfm import survey as S
import keystone_env  # noqa: E402  (next to this script)
from keystone_parity import HERE, prepare

FUNCTIONS = ("triangulate_images", "complete_tracks", "merge_tracks", "retriangulate", "filter_points",
             "filter_negative_depth")


def keystone(job: Path, out: Path, direct_max: int) -> dict:
    folder = out / "keystone"
    if not (folder / "timings.json").exists():
        started = time.perf_counter()
        extra = ["--direct-max", str(direct_max)] if direct_max else []
        subprocess.run([str(keystone_env.python()), "-P", "-X", "utf8", str(HERE / "keystone_rounds.py"), str(job), str(folder),
                        *extra], check=True)
        wall = time.perf_counter() - started
        timings = json.loads((folder / "timings.json").read_text())
        timings["steps"]["process wall"] = wall
        (folder / "timings.json").write_text(json.dumps(timings, indent=1))
    with np.load(folder / "model.npz") as z:
        model = {k: z[k] for k in z.files}
    return dict(model=model, **json.loads((folder / "timings.json").read_text()))


class Timer:
    """Per-step and per-function times of the Slang path (every Tracks call waits for the GPU)."""

    def __init__(self) -> None:
        self.steps, self.functions = defaultdict(float), defaultdict(float)
        self.phase, self.calls, self.adjusted = "", 0, {}
        self._patch()

    def wrap(self, table, name, fn):
        def wrapped(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                table[name() if callable(name) else name] += time.perf_counter() - start
        return wrapped

    def _patch(self) -> None:
        for name in FUNCTIONS:
            setattr(Tracks, name, self.wrap(self.functions, lambda n=name: f"{self.phase}{n}", getattr(Tracks, name)))
        R.Refinement.bundle_adjust = self.wrap(self.functions, "bundle_adjust", R.Refinement.bundle_adjust)
        refine = KS.refine

        def stage(*args):
            self.calls += 1
            return self.wrap(self.steps, "refine rough" if self.calls % 2 else "refine fine", refine)(*args)

        KS.refine = stage
        KS.SlangAdjuster.build = self.wrap(self.steps, "build scenes", KS.SlangAdjuster.build)
        adjust, dense = KS.SlangAdjuster.adjust, KS.SlangAdjuster.dense_points

        def adjusting(gpu, *args, **kwargs):
            self.phase = ""
            result = adjust(gpu, *args, **kwargs)
            self.adjusted = dict(error=float(result[5]), observations=int(result[4].sum()))
            return result

        def points(gpu, *args):
            self.phase = "points:"
            return dense(gpu, *args)

        KS.SlangAdjuster.adjust = self.wrap(self.steps, "adjust", adjusting)
        KS.SlangAdjuster.dense_points = self.wrap(self.steps, "points", points)
        S.colours = self.wrap(self.steps, "colours", S.colours)

    def reset(self) -> None:
        self.steps.clear()
        self.functions.clear()
        self.calls = 0


def slang(job: Path, backend: str, timer: Timer, direct_max: int) -> list[dict]:
    """Cold and warm runs on one device."""
    spec = json.loads(job.read_text(encoding="utf-8"))
    runs = []
    started = time.perf_counter()
    device = Gpu.create(backend)
    gpu = KS.SlangAdjuster(device)
    if direct_max:
        gpu.direct_max = direct_max
    opened = time.perf_counter() - started
    try:
        for _ in range(2):
            timer.reset()
            start = time.perf_counter()
            sv = S.Survey(spec)
            timer.steps["survey"] = time.perf_counter() - start
            model = S.run_group(sv, sv.groups[0], gpu, spec)
            timer.steps["total"] = time.perf_counter() - start + (opened if not runs else 0.0)
            if not runs:
                timer.steps["start (device)"] = opened
            runs.append(dict(model=model, steps=dict(timer.steps), functions=dict(timer.functions),
                             adjusted=dict(timer.adjusted)))
    finally:
        gpu.close()
        device.close()
    return runs


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = (np.trace(a @ np.transpose(b, (0, 2, 1)), axis1=1, axis2=2) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def compare(ref: dict, ours: dict) -> dict:
    k, s = ref["model"], ours["model"]
    names_k, names_s = [str(n) for n in k["names"]], [str(n) for n in s["names"]]
    common = sorted(set(names_k) & set(names_s))
    ik = np.array([names_k.index(n) for n in common])
    js = np.array([names_s.index(n) for n in common])
    shift = np.linalg.norm(k["centres"][ik] - s["centres"][js], axis=1)
    turn = angle_deg(k["rotations"][ik], s["rotations"][js])
    pk, ps = k["params"], s["params"]
    same_shape = pk.shape == ps.shape
    return {
        "photos": {"keystone": len(names_k), "slang": len(names_s), "common": len(common)},
        "adjusted_error_px": {"keystone": ref["adjusted"]["error"], "slang": ours["adjusted"]["error"]},
        "adjusted_observations": {"keystone": ref["adjusted"]["observations"], "slang": ours["adjusted"]["observations"]},
        "error_px": {"keystone": float(k["error"]), "slang": float(s["error"])},
        "points": {"keystone": len(k["points"]), "slang": len(s["points"])},
        "centre_m": {"median": float(np.median(shift)), "max": float(shift.max())},
        "rotation_deg": {"median": float(np.median(turn)), "max": float(turn.max())},
        "params": {"keystone": pk.tolist(), "slang": ps.tolist(),
                   "max_rel": float((np.abs(pk - ps) / (np.abs(pk) + 1e-12)).max()) if same_shape else None,
                   "focal_px": float(np.abs(pk[:, :2] - ps[:, :2]).max()) if same_shape else None,
                   "principal_px": float(np.abs(pk[:, 2:4] - ps[:, 2:4]).max()) if same_shape else None,
                   "distortion_abs": float(np.abs(pk[:, 4:] - ps[:, 4:]).max()) if same_shape else None},
        "extent_m": float(np.ptp(k["centres"], axis=0).max()),
    }


def report(ref: dict, results: dict) -> str:
    lines = ["# Keystone's alignment in Slang against Keystone's worker", "",
             f"{ref['device']}. Keystone: `keystone_worker.py` in its own Python (PyTorch, CUDA). Slang: "
             "`engine.sfm.align`, cold (first run in the process: device, shaders, pipelines) "
             "and warm (again on the same device).", ""]
    for backend, runs in results.items():
        c = runs[0]["comparison"]
        lines += [f"## {backend}", "",
                  "| | Keystone | Slang |", "|---|---|---|",
                  f"| photos | {c['photos']['keystone']} | {c['photos']['slang']} (common {c['photos']['common']}) |",
                  f"| adjusted: observations | {c['adjusted_observations']['keystone']:,} | "
                  f"{c['adjusted_observations']['slang']:,} |",
                  f"| adjusted: mean error px | {c['adjusted_error_px']['keystone']:.4f} | "
                  f"{c['adjusted_error_px']['slang']:.4f} |",
                  f"| points | {c['points']['keystone']:,} | {c['points']['slang']:,} |",
                  f"| points: mean error px | {c['error_px']['keystone']:.4f} | {c['error_px']['slang']:.4f} |", "",
                  f"Camera centres differ by {c['centre_m']['median'] * 1e3:.2f} mm median, "
                  f"{c['centre_m']['max'] * 1e3:.2f} mm max (site {c['extent_m']:.0f} m across); rotations by "
                  f"{c['rotation_deg']['median']:.5f} deg median, {c['rotation_deg']['max']:.5f} deg max. Intrinsics: "
                  f"focal {c['params']['focal_px']:.3f} px, principal point {c['params']['principal_px']:.3f} px, "
                  f"distortion {c['params']['distortion_abs']:.2e} (largest differences).", "",
                  "| step (s) | Keystone | Slang cold | Slang warm |", "|---|---|---|---|"]
        names = list(dict.fromkeys([*ref["steps"], *runs[0]["steps"]]))
        for name in names:
            row = [ref["steps"].get(name), runs[0]["steps"].get(name), runs[1]["steps"].get(name)]
            lines.append(f"| {name} | " + " | ".join("" if v is None else f"{v:.3f}" for v in row) + " |")
        lines += ["", "| function (s) | Keystone | Slang cold | Slang warm |", "|---|---|---|---|"]
        for name in dict.fromkeys([*ref["functions"], *runs[0]["functions"]]):
            row = [ref["functions"].get(name), runs[0]["functions"].get(name), runs[1]["functions"].get(name)]
            lines.append(f"| {name} | " + " | ".join("" if v is None else f"{v:.3f}" for v in row) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backends", default="vulkan,d3d12")
    parser.add_argument("--direct-max", type=int, default=0,
                        help="largest reduced system solved densely on both sides (1: conjugate gradients always)")
    args = parser.parse_args()
    job, _ = prepare(args.photos, args.out)
    out = args.out / ("rounds" if not args.direct_max else f"rounds_direct_max_{args.direct_max}")
    out.mkdir(parents=True, exist_ok=True)
    ref = keystone(job, out, args.direct_max)
    timer = Timer()
    results = {}
    for backend in args.backends.split(","):
        runs = slang(job, backend, timer, args.direct_max)
        for run in runs:
            run["comparison"] = compare(ref, run)
        np.savez(out / f"slang_{backend}.npz", **runs[0]["model"])
        results[backend] = runs
    clean = {b: [{k: v for k, v in r.items() if k != "model"} for r in runs] for b, runs in results.items()}
    (out / "rounds_parity.json").write_text(json.dumps(
        {"keystone": {k: v for k, v in ref.items() if k != "model"}, "slang": clean}, indent=1))
    text = report(ref, results)
    (out / "rounds_parity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
