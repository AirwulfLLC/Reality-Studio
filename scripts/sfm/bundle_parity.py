"""Slang bundle adjustment against Keystone's on a real alignment.

    python scripts/sfm/bundle_parity.py <photos folder> <output folder> [--backends vulkan,d3d12]

Prepares the photos as ``keystone_parity.py`` does, aligns them with Keystone recording each of its
bundle adjustments (``keystone_dump.py``), reruns every one from the same start with
``engine.sfm.bundle`` and compares the results by Keystone's float64 cost. Writes
``bundle_parity.json`` and ``bundle_parity.md`` to ``<output>/bundle``."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from engine.backend.compute.device import create_device
from engine.backend.compute.gpu import CommandRecorder, GpuRuntime
from engine.backend.compute.kernels import KernelLibrary
from engine.sfm import reference as ref
from engine.sfm.bundle import bundle_adjust
from engine.sfm.state import SceneState
import keystone_env  # noqa: E402  (next to this script)
from keystone_parity import HERE, prepare


def keystone(job: Path, out: Path) -> tuple[Path, float]:
    bundles = out / "keystone_state_bundles.npz"
    if bundles.exists():
        return bundles, 0.0
    started = time.perf_counter()
    subprocess.run([str(keystone_env.python()), "-P", "-X", "utf8", str(HERE / "keystone_dump.py"), str(job),
                    str(out / "keystone_state.npz")], check=True)
    return bundles, time.perf_counter() - started


def load_calls(path: Path) -> list[dict]:
    with np.load(path) as z:
        return [{k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}_")} for i in range(int(z["count"]))]


def centres(rotations, translations):
    return -np.einsum("nji,nj->ni", rotations, translations)


def angle_deg(a, b):
    cos = (np.einsum("nij,nij->n", a, b) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def run_call(device, shared: dict, call: dict) -> dict:
    model = str(call["model"])
    fixed = [tuple(int(v) for v in f) for f in call["fixed"]]
    options = dict(max_iterations=int(call["max_iterations"]), function_tolerance=float(call["function_tolerance"]),
                   gradient_tolerance=float(call["gradient_tolerance"]))
    started = time.perf_counter()
    state = SceneState(device, model, call["params"], call["image_camera"], call["rotations"], call["translations"],
                       call["points"], call["obs_image"], call["obs_point"], call["obs_xy"], **shared)
    upload_s = time.perf_counter() - started
    started = time.perf_counter()
    summary = bundle_adjust(state, call["free_params"], call["constant_pose"], fixed, call["constant_camera"],
                            **options)
    adjust_s = time.perf_counter() - started
    problem = ref.Problem(model, call["params"], call["image_camera"], call["obs_image"], call["obs_point"],
                          call["obs_xy"], call["free_params"], call["constant_pose"], fixed, call["constant_camera"])
    ours = (state.rotations, state.translations, state.params, state.read_points())
    theirs = (call["out_rotations"], call["out_translations"], call["out_params"], call["out_points"])
    start = (call["rotations"], call["translations"], call["params"], call["points"])
    initial, cost_ours, cost_theirs = problem.evaluate(start), problem.evaluate(ours), problem.evaluate(theirs)
    observed = np.bincount(call["obs_point"], minlength=len(call["points"])) >= 3
    free = np.asarray(call["free_params"], dtype=np.int64)
    params_rel = (np.abs(ours[2][:, free] - theirs[2][:, free]) / np.abs(theirs[2][:, free]).clip(1e-12)).max() \
        if len(free) else 0.0
    return {
        "observations": len(call["obs_image"]), "points": len(call["points"]), "free_params": free.tolist(),
        "iterations": {"keystone": int(call["iterations"]), "slang": int(summary["iterations"])},
        "cost": {"start": initial, "keystone": cost_theirs, "slang": cost_ours,
                 "relative_gap": (cost_ours - cost_theirs) / cost_theirs,
                 "relative_decrease": (initial - cost_theirs) / initial},
        "centre_m": float(np.abs(centres(*ours[:2]) - centres(*theirs[:2])).max()),
        "rotation_deg": float(angle_deg(ours[0], theirs[0]).max()),
        "params_rel": float(params_rel),
        "points_m": {"median": float(np.median(np.abs(ours[3] - theirs[3]).max(1)[observed])),
                     "p99": float(np.percentile(np.abs(ours[3] - theirs[3]).max(1)[observed], 99))},
        "seconds": {"keystone": float(call["seconds"]), "slang": adjust_s, "slang_upload": upload_s},
    }


def compare(calls: list[dict], backend: str) -> list[dict]:
    device = create_device(backend)
    shared = dict(commands=CommandRecorder(GpuRuntime(device)), kernels=KernelLibrary(device))
    run_call(device, shared, calls[0])  # Compiles the kernels and creates their pipelines.
    results = [run_call(device, shared, call) for call in calls]
    device.close()
    return results


def report(calls: list[dict], results: dict, keystone_s: float) -> str:
    lines = ["# Slang bundle adjustment against Keystone", "",
             f"{len(calls)} bundle adjustments of Keystone's alignment, model {calls[0]['model']}, rerun from the "
             "same start with the same options; costs are Keystone's float64 soft-L1 cost.",
             f"Keystone's alignment run took {keystone_s:.1f} s with its Python start." if keystone_s else "", ""]
    for backend, rows in results.items():
        lines += [f"## {backend}", "",
                  "| # | obs | free | iterations K/S | cost start | Keystone | Slang | gap | centre m | rot deg "
                  "| params rel | points p99 m | Keystone s | Slang s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows):
            c = r["cost"]
            lines.append(
                f"| {i} | {r['observations']:,} | {len(r['free_params'])} | {r['iterations']['keystone']}/"
                f"{r['iterations']['slang']} | {c['start']:.2f} | {c['keystone']:.4f} | {c['slang']:.4f} | "
                f"{c['relative_gap']:+.1e} | {r['centre_m']:.1e} | {r['rotation_deg']:.1e} | {r['params_rel']:.1e} | "
                f"{r['points_m']['p99']:.1e} | {r['seconds']['keystone']:.3f} | {r['seconds']['slang']:.3f} |")
        total_k = sum(r["seconds"]["keystone"] for r in rows)
        total_s = sum(r["seconds"]["slang"] for r in rows)
        lines += ["", f"Total: Keystone {total_k:.2f} s, Slang {total_s:.2f} s "
                  f"(plus {sum(r['seconds']['slang_upload'] for r in rows):.2f} s of uploads).", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backends", default="vulkan,d3d12")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job, _ = prepare(args.photos, args.out)
    out = args.out / "bundle"
    out.mkdir(exist_ok=True)
    bundles, keystone_s = keystone(job, out)
    calls = load_calls(bundles)
    results = {b: compare(calls, b) for b in args.backends.split(",")}
    (out / "bundle_parity.json").write_text(json.dumps({"keystone_s": keystone_s, "results": results}, indent=1))
    text = report(calls, results, keystone_s)
    (out / "bundle_parity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
