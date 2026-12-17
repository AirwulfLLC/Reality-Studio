# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Working copies of photos at a reduced size, EXIF kept, in a pool of processes.

Run as ``python -m engine.survey.shrink SIZE LIST`` where LIST holds ``source<TAB>dest`` lines, with
a third column ``360`` for a panorama, whose copy is the sheet of its faces (:mod:`engine.sfm.cube`):
its own process, so decoding never competes with the viewer for the interpreter lock."""
from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path


def exif_bytes(im) -> bytes | None:
    """The photo's EXIF for a JPEG copy: as stored in a JPEG, PNG or WebP; for a TIFF, its camera, GPS and
    shot tags only (the rest describe the TIFF's own pixels)."""
    if im.info.get("exif"):
        data = im.info["exif"]
        return data if data.startswith(b"Exif\0\0") else b"Exif\0\0" + data  # WebP stores it bare
    found = im.getexif()
    if not found:
        return None
    from PIL import Image
    clean = Image.Exif()
    for tag in (271, 272, 274):  # make, model, orientation
        if tag in found:
            clean[tag] = found[tag]
    for ifd in (0x8769, 0x8825):  # shot settings, GPS
        if found.get_ifd(ifd):
            clean.get_ifd(ifd).update(found.get_ifd(ifd))
    return clean.tobytes() if len(clean) or any(clean.get_ifd(i) for i in (0x8769, 0x8825)) else None


def shrink(job: tuple[str, str, int]) -> str:
    from PIL import Image
    src, dst, size = job
    dst = Path(dst)
    if dst.is_file():
        return ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with Image.open(src) as im:
        exif = exif_bytes(im)
        scale = size / max(im.size)
        if scale >= 1.0:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
            return ""
        target = (round(im.size[0] * scale), round(im.size[1] * scale))
        im.draft("RGB", target)
        small = im.convert("RGB").resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0)
    small.save(tmp, "JPEG", quality=94, **({"exif": exif} if exif else {}))
    tmp.replace(dst)
    return ""


def write_sheets(jobs: list[tuple[str, str]]) -> None:
    """The sheets of these panoramas. In threads: OpenCV does all of it without the interpreter, and
    they share the tables that say where each pixel comes from."""
    import cv2

    from engine.sfm import cube
    cv2.setNumThreads(1)
    maps: dict = {}

    def one(job: tuple[str, str]) -> None:
        src, dst = job[0], Path(job[1])
        if dst.is_file():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        cube.write_sheet(Path(src), tmp, maps=maps)
        tmp.replace(dst)

    one(jobs[0])  # Makes the tables, for most all that are needed.
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as pool:
        list(pool.map(one, jobs[1:]))


def main() -> None:
    size, listing = int(sys.argv[1]), Path(sys.argv[2])
    rows = [line.split("\t") for line in listing.read_text(encoding="utf-8").splitlines() if line]
    whole = [(src, dst) for src, dst, *more in rows if more]
    if whole:
        write_sheets(whole)
    jobs = [(src, dst, size) for src, dst, *more in rows if not more]
    if jobs:
        with ProcessPoolExecutor() as pool:
            list(pool.map(shrink, jobs, chunksize=4))


if __name__ == "__main__":
    main()
