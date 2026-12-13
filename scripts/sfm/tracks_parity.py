"""Slang triangulation and track maintenance against Keystone's on a real alignment.

    python scripts/sfm/tracks_parity.py <photos folder> <output folder> [--backends vulkan,d3d12]

Prepares the photos as ``keystone_parity.py`` does, aligns them with Keystone recording every call
of its track functions (``keystone_dump.py``), reruns each call from Keystone's state before it with
``engine.sfm.tracks`` and compares the states after. Completion, merging and the filters are
deterministic and should match exactly; triangulation draws random pairs for sets above 15
members (torch's generator against a hash), so it is compared as tracks and statistics. Writes
``tracks_parity.json`` and ``tracks_parity.md`` to ``<output>/tracks``."""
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
from engine.sfm.state import SceneState
from engine.sfm.tracks import Tracks
import keystone_env  # noqa: E402  (next to this script)
from keystone_parity import HERE, prepare


def keystone(job: Path, out: Path) -> tuple[Path, float]:
    folder = out / "keystone_state_tracks"
    if (out / "keystone_state.npz").exists():
        return folder, 0.0
    started = time.perf_counter()
    subprocess.run([str(keystone_env.python()), "-P", "-X", "utf8", str(HERE / "keystone_dump.py"), str(job),
                    str(out / "keystone_state.npz")], check=True)
    return folder, time.perf_counter() - started


def load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


class Scene:
    """One Keystone SceneState on the GPU: a SceneState for the cameras and its Tracks."""

    def __init__(self, device, shared: dict, scene: dict) -> None:
        self.scene = scene
        n = len(scene["counts"])
        self.registered = scene["registered"].astype(bool)
        eye = np.repeat(np.eye(3)[None], n, 0)
        state = SceneState(device, str(scene["model"]), np.zeros((len(scene["widths"]), int(_params(scene)))),
                           scene["image_camera"], eye, np.zeros((n, 3)), np.zeros((0, 3)), np.zeros(0, int),
                           np.zeros(0, int), np.zeros((0, 2)), origin=np.zeros(3), **shared)
        keypoints = np.split(scene["xy"], np.cumsum(scene["counts"])[:-1])
        sizes = np.stack([scene["heights"][scene["image_camera"]], scene["widths"][scene["image_camera"]]], 1)
        self.tracks = Tracks(state, keypoints, scene["matches"], scene["match_pair"], scene["pair_images"], sizes,
                             max_angle_error=float(scene["max_angle_error"]),
                             min_triangulation_angle=float(scene["min_triangulation_angle"]),
                             max_reprojection_error=float(scene["max_reprojection_error"]))
        self.state = state

    def start(self, call: dict) -> None:
        rotations, translations = call["rotations"].copy(), call["translations"].copy()
        rotations[~self.registered], translations[~self.registered] = np.nan, np.nan
        self.state.set_poses(rotations, translations)
        self.state.set_params(call["params"])
        self.tracks.load(call["point_of"], call["xyz"], call["alive"])

    def run(self, name: str, call: dict) -> tuple[int, float]:
        args = (call["images"].astype(bool),) if name == "triangulate_images" else ()
        started = time.perf_counter()
        result = getattr(self.tracks, name)(*args)
        return result, time.perf_counter() - started


def _params(scene: dict) -> int:
    return ref.model_info(str(scene["model"])).num_params


def errors_px(scene: dict, call: dict, point_of: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Reprojection errors (px) of all observations."""
    keypoints = np.flatnonzero(point_of >= 0)
    images = np.repeat(np.arange(len(scene["counts"])), scene["counts"])[keypoints]
    camera = np.einsum("nij,nj->ni", call["rotations"][images], xyz[point_of[keypoints]]) \
        + call["translations"][images]
    pixels, valid = ref.project(str(scene["model"]), call["params"][scene["image_camera"][images]], camera)[:2]
    errors = np.linalg.norm(pixels - scene["xy"][keypoints], axis=1)
    return errors[valid]


def tracks_of(point_of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per keypoint: the lowest keypoint of its track and the track length (-1, 0 when none)."""
    observed = point_of >= 0
    size = max(int(point_of.max()) + 1, 1) if observed.any() else 1
    low = np.full(size, len(point_of))
    np.minimum.at(low, point_of[observed], np.flatnonzero(observed))
    length = np.bincount(point_of[observed], minlength=size)
    canon, lengths = np.full(len(point_of), -1), np.zeros(len(point_of), np.int64)
    canon[observed], lengths[observed] = low[point_of[observed]], length[point_of[observed]]
    return canon, lengths


def compare_call(scene: dict, call: dict, name: str, ours: tuple, result: int, seconds: float) -> dict:
    point_of, xyz, alive = ours
    theirs_po, theirs_xyz, theirs_alive = call["out_point_of"].astype(np.int64), call["out_xyz"], call["out_alive"]
    canon_k, len_k = tracks_of(theirs_po)
    canon_s, len_s = tracks_of(point_of)
    observed_k = theirs_po >= 0
    same = observed_k & (canon_s == canon_k) & (len_s == len_k)
    track_ok = np.ones(len(theirs_xyz), bool)
    np.logical_and.at(track_ok, theirs_po[observed_k], same[observed_k])
    live_k = theirs_alive & (np.bincount(theirs_po[observed_k], minlength=len(theirs_xyz)) > 0)
    matched = np.flatnonzero(live_k & track_ok)
    if len(matched):
        first = np.full(len(theirs_xyz), -1)
        first[theirs_po[observed_k]] = np.flatnonzero(observed_k)
        shift = np.linalg.norm(xyz[point_of[first[matched]]] - theirs_xyz[matched], axis=1)
    else:
        shift = np.zeros(1)
    e_k, e_s = errors_px(scene, call, theirs_po, theirs_xyz), errors_px(scene, call, point_of, xyz)
    obs_s = point_of >= 0
    return {
        "function": name, "scene": int(call["scene"]),
        "result": {"keystone": int(call["result"]), "slang": int(result)},
        "observations": {"before": int((call["point_of"] >= 0).sum()), "keystone": int(observed_k.sum()),
                         "slang": int(obs_s.sum())},
        "points": {"before": int(call["alive"].sum()), "keystone": int(live_k.sum()),
                   "slang": int((alive & (np.bincount(point_of[obs_s], minlength=len(xyz)) > 0)).sum())},
        "same_point_of": float((point_of == theirs_po).mean()) if len(xyz) == len(theirs_xyz) else None,
        "identical_tracks": {"observations": float(same.sum() / max(observed_k.sum(), 1)),
                             "points": float(len(matched) / max(live_k.sum(), 1))},
        "shift_m": {"median": float(np.median(shift)), "p99": float(np.percentile(shift, 99)),
                    "max": float(shift.max())},
        "track_length": {"keystone": float(len_k[observed_k].mean()) if observed_k.any() else 0.0,
                         "slang": float(len_s[obs_s].mean()) if obs_s.any() else 0.0},
        "error_px": {"keystone": float(e_k.mean()) if len(e_k) else 0.0, "slang": float(e_s.mean()) if len(e_s) else 0.0},
        "seconds": {"keystone": float(call["seconds"]), "slang": seconds},
    }


def compare(folder: Path, backend: str) -> list[dict]:
    device = create_device(backend)
    shared = dict(commands=CommandRecorder(GpuRuntime(device)), kernels=KernelLibrary(device))
    scenes, gpu = {}, {}
    calls = sorted(folder.glob("[0-9][0-9][0-9]_*.npz"))
    warm = set()
    results = []
    for path in calls:
        name = path.stem.split("_", 1)[1]
        call = load(path)
        s = int(call["scene"])
        if s not in gpu:
            scenes[s] = load(folder / f"scene_{s}.npz")
            gpu[s] = Scene(device, shared, scenes[s])
        if name not in warm:  # Compiles the kernels and creates their pipelines.
            gpu[s].start(call)
            gpu[s].run(name, call)
            warm.add(name)
        gpu[s].start(call)
        result, seconds = gpu[s].run(name, call)
        results.append(compare_call(scenes[s], call, name, gpu[s].tracks.read(), result, seconds))
    device.close()
    return results


def report(results: dict, keystone_s: float) -> str:
    lines = ["# Slang triangulation and tracks against Keystone", "",
             "Every track function call of Keystone's alignment, rerun from Keystone's state before it. "
             "Identical tracks: share of Keystone's observations whose whole track (its set of keypoints) "
             "Slang has too; shift: distance between the points of identical tracks.",
             f"Keystone's alignment run took {keystone_s:.1f} s with its Python start." if keystone_s else "", ""]
    for backend, rows in results.items():
        lines += [f"## {backend}", "",
                  "| # | function | result K/S | obs K/S | points K/S | identical obs | shift median/p99/max m | "
                  "length K/S | error px K/S | Keystone ms | Slang ms |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows):
            lines.append(
                f"| {i} | {r['function']} | {r['result']['keystone']:,}/{r['result']['slang']:,} | "
                f"{r['observations']['keystone']:,}/{r['observations']['slang']:,} | "
                f"{r['points']['keystone']:,}/{r['points']['slang']:,} | "
                f"{r['identical_tracks']['observations'] * 100:.2f}% | "
                f"{r['shift_m']['median']:.0e}/{r['shift_m']['p99']:.0e}/{r['shift_m']['max']:.0e} | "
                f"{r['track_length']['keystone']:.2f}/{r['track_length']['slang']:.2f} | "
                f"{r['error_px']['keystone']:.3f}/{r['error_px']['slang']:.3f} | "
                f"{r['seconds']['keystone'] * 1e3:.1f} | {r['seconds']['slang'] * 1e3:.1f} |")
        lines += ["", "| function | calls | Keystone s | Slang s |", "|---|---|---|---|"]
        for name in dict.fromkeys(r["function"] for r in rows):
            part = [r for r in rows if r["function"] == name]
            lines.append(f"| {name} | {len(part)} | {sum(r['seconds']['keystone'] for r in part):.3f} | "
                         f"{sum(r['seconds']['slang'] for r in part):.3f} |")
        lines.append(f"| total | {len(rows)} | {sum(r['seconds']['keystone'] for r in rows):.3f} | "
                     f"{sum(r['seconds']['slang'] for r in rows):.3f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backends", default="vulkan,d3d12")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job, _ = prepare(args.photos, args.out)
    out = args.out / "tracks"
    out.mkdir(exist_ok=True)
    folder, keystone_s = keystone(job, out)
    results = {b: compare(folder, b) for b in args.backends.split(",")}
    (out / "tracks_parity.json").write_text(json.dumps({"keystone_s": keystone_s, "results": results}, indent=1))
    text = report(results, keystone_s)
    (out / "tracks_parity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
