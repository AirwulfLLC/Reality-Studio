"""Slang camera kernels against Keystone on a real alignment.

    python scripts/sfm/keystone_parity.py <photos folder> <output folder> [--backends vulkan,d3d12]

Prepares the photos as the survey does (working copies, features and matches, start poses
from GPS and gimbal) into ``<output>/_survey``, aligns them with Keystone in its own Python
(``keystone_dump.py``), then evaluates the residuals and Jacobians of Keystone's final state with
``engine.sfm`` and writes ``parity.json`` and ``parity.md`` to the output folder."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from engine.backend.compute.device import create_device
from engine.frontend.reconstruction.tools import ReconTools
from engine.sfm.correspondences import Correspondences
from engine.sfm.gpu import Gpu
from engine.sfm.state import SceneState, world_rotation_jacobian
from engine.survey import keystone as K
from engine.survey.engine import SurveyEngine, SurveyOptions
import keystone_env  # noqa: E402  (next to this script)

HERE = Path(__file__).resolve().parent


def prepare(photos: Path, out: Path) -> tuple[Path, dict]:
    """The Keystone job of the photos, reusing ``<out>/_survey`` when it is already there."""
    job = out / "_survey" / "parity" / "job.json"
    if job.exists():
        return job, json.loads((out / "prepare.json").read_text())
    engine = SurveyEngine([photos], out, ReconTools().resolve("colmap"), SurveyOptions(), print)
    engine.work.mkdir(parents=True, exist_ok=True)
    engine._step("reading photos", engine._read)
    names = engine.photos.kept
    engine._step("preparing photos", lambda: engine._shrink(names))
    gpu = Gpu.create()
    try:
        found = Correspondences(gpu, engine.database, engine.images)
        shot = engine.photos.photos
        engine._step("features", lambda: found.extract({n: shot[n].camera for n in names},
                                                        {n: (shot[n].lat, shot[n].lon, shot[n].alt) for n in names}))
        pairs = engine.photos.pairs()
        engine._step("matching", lambda: found.match(pairs))
        found.close()
    finally:
        gpu.close()
    chosen = [engine.photos.photos[n] for n in names]
    rots, centres = K.start_poses(chosen, engine.frame.zone)
    looks = np.array([engine.photos.look[n] for n in names])
    job.parent.mkdir(parents=True, exist_ok=True)
    np.savez(job.parent / "start.npz", names=np.array(names), rotations=rots, centres=centres, looks=looks)
    job.write_text(json.dumps({"start": str(job.parent / "start.npz"), "database": str(engine.database),
                               "images": str(engine.images), "out": str(job.parent / "models"),
                               "chunk_photos": K.CHUNK_PHOTOS, "memory_gb": 0.0}), encoding="utf-8")
    info = {"photos": len(names), "pairs": len(pairs), "timings_s": engine.timings}
    (out / "prepare.json").write_text(json.dumps(info, indent=1))
    return job, info


def keystone(job: Path, dump: Path) -> float:
    if not dump.exists():
        started = time.perf_counter()
        subprocess.run([str(keystone_env.python()), "-P", "-X", "utf8", str(HERE / "keystone_dump.py"), str(job), str(dump)],
                       check=True)
        return time.perf_counter() - started
    return 0.0


def stats(a: np.ndarray, b: np.ndarray, rows: np.ndarray) -> dict:
    """Absolute and per-row relative differences of a against b (relative to the row's largest
    reference entry)."""
    diff = np.abs(a - b)[rows]
    scale = np.abs(b[rows]).max(axis=-1, keepdims=True) + 1e-12
    rel = diff / scale
    return {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
            "max_rel": float(rel.max()), "mean_rel": float(rel.mean()),
            "p99_rel": float(np.percentile(rel.max(axis=tuple(range(1, rel.ndim))), 99))}


def median_time(fn, repeats: int = 20) -> float:
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def compare(dump: dict, backend: str) -> dict:
    device = create_device(backend)
    started = time.perf_counter()
    state = SceneState(device, str(dump["model"]), dump["params"], dump["image_camera"], dump["rotations"],
                       dump["translations"], dump["points"], dump["obs_image"], dump["obs_point"], dump["obs_xy"])
    upload_s = time.perf_counter() - started
    residuals, valid, j_camera, j_point = state.jacobians()
    rotations = dump["rotations"][dump["obs_image"]]
    j_world = world_rotation_jacobian(j_camera.astype(np.float64), rotations, state.origin)
    rows = valid & dump["valid"]
    weight = (1 + (residuals.astype(np.float64) ** 2).sum(-1)) ** -0.25

    def run(record):
        record()
        state._finish()

    result = {
        "valid_mismatch": int((valid != dump["valid"]).sum()),
        "residual_px": stats(residuals, dump["residuals"], rows),
        "j_rotation": stats(j_world[:, :, :3], dump["j_camera"][:, :, :3], rows),
        "j_translation": stats(j_world[:, :, 3:6], dump["j_camera"][:, :, 3:6], rows),
        "j_intrinsics": stats(j_world[:, :, 6:], dump["j_camera"][:, :, 6:], rows),
        "j_point": stats(j_point, dump["j_point"], rows),
        "weighted_residual_px": stats(residuals * weight[:, None], dump["weighted"], rows),
        "timings_ms": {
            "upload": upload_s * 1e3,
            "residuals_gpu": median_time(lambda: run(state.record_residuals)) * 1e3,
            "jacobians_gpu": median_time(lambda: run(state.record_jacobians)) * 1e3,
            "jacobians_with_readback": median_time(state.jacobians) * 1e3,
        },
    }
    device.close()
    return result


def report(info: dict, dump: dict, results: dict, keystone_s: float) -> str:
    n_obs = len(dump["obs_image"])
    lines = [
        "# Slang camera kernels against Keystone",
        "",
        f"{info['photos']} photos, {len(dump['rotations'])} aligned, {len(dump['points']):,} points, "
        f"{n_obs:,} observations; model {dump['model']}; Keystone's error {float(dump['error']):.3f} px; "
        f"{dump['device']}.",
        "",
        f"Preparation {sum(info['timings_s'].values()):.1f} s ({info['timings_s']}); Keystone alignment "
        f"{float(dump['align_s']):.1f} s" + (f" ({keystone_s:.1f} s with its Python start)." if keystone_s else "."),
        "",
        "| | " + " | ".join(results) + " |",
        "|---|" + "---|" * len(results),
    ]
    keys = ["residual_px", "weighted_residual_px", "j_rotation", "j_translation", "j_intrinsics", "j_point"]
    for key in keys:
        for field in ("max_abs", "mean_abs", "max_rel", "p99_rel"):
            lines.append(f"| {key} {field} | " + " | ".join(f"{r[key][field]:.3g}" for r in results.values()) + " |")
    lines.append("| invalid mismatches | " + " | ".join(str(r["valid_mismatch"]) for r in results.values()) + " |")
    lines += ["", "Timings, median of 20 (ms):", "",
              "| | Keystone (PyTorch CUDA) | " + " | ".join(f"Slang {b}" for b in results) + " |",
              "|---|---|" + "---|" * len(results),
              f"| residuals | {float(dump['t_residuals']) * 1e3:.2f} | "
              + " | ".join(f"{r['timings_ms']['residuals_gpu']:.2f}" for r in results.values()) + " |",
              f"| residuals + Jacobians | {float(dump['t_jacobians']) * 1e3:.2f} | "
              + " | ".join(f"{r['timings_ms']['jacobians_gpu']:.2f}" for r in results.values()) + " |",
              "| same, read back to the host | | "
              + " | ".join(f"{r['timings_ms']['jacobians_with_readback']:.2f}" for r in results.values()) + " |",
              "",
              "Keystone's times are Problem.evaluate (soft-L1 weights and cost included); Slang's are one "
              "dispatch and its wait, results left on the GPU.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backends", default="vulkan,d3d12")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job, info = prepare(args.photos, args.out)
    dump_path = args.out / "keystone_state.npz"
    keystone_s = keystone(job, dump_path)
    with np.load(dump_path) as z:
        dump = {k: z[k] for k in z.files}
    results = {b: compare(dump, b) for b in args.backends.split(",")}
    (args.out / "parity.json").write_text(json.dumps({"prepare": info, "keystone_s": keystone_s,
                                                       "results": results}, indent=1))
    text = report(info, dump, results, keystone_s)
    (args.out / "parity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
