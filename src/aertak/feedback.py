"""Feedback to the developer, posted as a public GitHub issue: a title, a description and, if the user
wants, pictures, the recent logs and this machine's description. Only the email address stays private."""
from __future__ import annotations

import io
import json
import os
import platform
import re
import secrets
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

from aertak import __version__, config, crash
from engine import computer

URL = os.environ.get("AERTAK_FEEDBACK_URL", "https://studio.aertak.com/api/feedback.php")
LOG_BYTES = 2 * 1024 * 1024  # of each log, its end
MAX_ZIP = 8 * 1024 * 1024  # what the site takes
MAX_PICTURES, MAX_PICTURE = 4, 2 * 1024 * 1024  # how many, and the bytes of each
LONGEST = 2560  # a picture's longer side, pixels


def picture(data) -> bytes:
    """Any picture (its file's bytes, or an open PIL image) as WebP, small enough to send and without its metadata (a photo's GPS position)."""
    from PIL import Image, ImageOps, WebPImagePlugin  # noqa: F401 - named, or PIL loads every format it knows
    try:
        with Image.open(io.BytesIO(data)) if isinstance(data, bytes) else data as image:
            if (isinstance(data, bytes) and image.format == "WEBP" and max(image.size) <= LONGEST and len(data) <= MAX_PICTURE
                    and not {"exif", "xmp"} & image.info.keys()):
                return data
            image = ImageOps.exif_transpose(image)
            clear = image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info
            image = image.convert("RGBA" if clear else "RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("That is not a picture that can be read (JPEG, PNG, WebP, BMP or TIFF).") from None
    image.info = {}
    side, quality = LONGEST, 85
    while True:
        image.thumbnail((side, side))
        out = io.BytesIO()
        image.save(out, "WEBP", quality=quality)
        if out.tell() <= MAX_PICTURE:
            return out.getvalue()
        side, quality = side * 3 // 4, 75


def _cpu() -> str:
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _memory_gb() -> float | None:
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "virtual_total",
                                                  "virtual_free", "extended")]
        status = Status()
        status.length = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.total / 2**30, 1)
        return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _video() -> list[str]:
    """Each graphics card with its memory and driver, as Windows registers them."""
    if os.name != "nt":
        return []
    import winreg
    found = []
    place = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for n in range(16):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{place}\{n:04d}") as k:
                name, driver = (str(winreg.QueryValueEx(k, v)[0]) for v in ("DriverDesc", "DriverVersion"))
                size = int(winreg.QueryValueEx(k, "HardwareInformation.qwMemorySize")[0]) / 2**30
        except (OSError, TypeError, ValueError):  # Virtual screens have no memory of their own.
            continue
        found.append(f"{name}, {size:.1f} GB, driver {driver}")
    return found


@lru_cache(maxsize=1)
def _gpus() -> tuple[str, ...]:
    return tuple(crash.gpus())  # a separate process: slow the first time, kept after


def machine() -> dict:
    """What this computer is: enough to reproduce a problem, nothing personal."""
    s = config.settings()
    try:
        free = round(shutil.disk_usage(config.work_dir()).free / 2**30, 1)
    except OSError:
        free = None
    return {"aertak": __version__, "system": platform.platform(), "python": sys.version.split()[0],
            "cpu": _cpu(), "cores": os.cpu_count(), "memory_gb": _memory_gb(), "gpus": list(_gpus()), "video_cards": _video(),
            "graphics_api": s.get("gpu_api") or "", "gpu": s.get("gpu") or "", "free_disk_gb": free}


def logs() -> dict[str, Path]:
    """The latest session's logs by name: its own (the one that did not end cleanly, if any, else the
    newest), Studio's (rewritten at each start), the service's (only its last start is sent) and those of
    the steps of the latest run and of the latest one that failed."""
    found = {p.name: p for p in (crash.find_log(), config.HOME / "studio.log", config.HOME / "service.log")
             if p is not None and p.is_file()}
    runs = _runs()
    for run in ([r for r in runs if r.get("state") == "failed"][-1:] + runs[-1:]):
        for path in dict.fromkeys(p for p in (*(s.get("log") for s in run["steps"]), run.get("log")) if p):
            if path not in map(str, found.values()) and Path(path).is_file():
                name = re.sub(r"[^\w-]+", "-", Path(path).parent.name, flags=re.A)
                found[f"run-{run['id']}-{name}.log"] = Path(path)
    return found


def _runs() -> list[dict]:
    """The queue's runs that have started, oldest first."""
    return sorted((r for r in config.read_json(config.HOME / "queue.json") or [] if r.get("started")),
                  key=lambda r: r["started"])


def _history() -> str:
    """The last runs and how each of their steps went."""
    lines = []
    for run in _runs()[-8:]:
        lines.append(f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(run['started']))}  run {run['id']}  "
                     f"{run.get('preset') or 'no preset'}: {run['state']}"
                     + (f"  ERROR: {run['error']}" if run.get("error") else ""))
        lines += [f"    {s['title']} ({s['item']}): {s['state']}, {100 * (s.get('fraction') or 0):.0f}%, "
                  f"{s.get('seconds') or 0:.0f} s {s.get('detail') or ''}".rstrip() for s in run["steps"]]
    return "\n".join(lines)


def _anonymous(data: bytes) -> bytes:
    """The log without the account's name in its paths, and without share links or keys: it is made public."""
    data = re.sub(rb"(?i)([\\/]+(?:users|home)[\\/]+)[^\\/:*?\"'<>|\r\n]+", rb"\1user", data)
    data = re.sub(rb"(/s/)[\w-]{8,}", rb"\1...", data)
    return re.sub(rb"(?i)((?:token|password|api[_-]?key|bearer)[\"']?\s*[=: ]\s*[\"']?)[\w.~+/-]{8,}", rb"\1...", data)


def _tail(path: Path, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - size))
        data = f.read()
    if path.name == "service.log":  # written to by every start: keep the last one
        start = data.rfind(b"[service] started")
        data = data[start:] if start >= 0 else data
    return _anonymous(data)


def report(with_logs: bool, with_machine: bool) -> bytes:
    """The zip sent along; empty when nothing is asked for."""
    if not (with_logs or with_machine):
        return b""
    size = LOG_BYTES
    while True:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            if with_machine:
                z.writestr("machine.json", json.dumps(machine(), indent=2))
            if with_logs and (history := _history()):
                z.writestr("runs.log", _anonymous(history.encode()))
            for name, path in logs().items() if with_logs else ():
                try:
                    z.writestr(name, _tail(path, size))
                except OSError:
                    pass
        if out.tell() <= MAX_ZIP or size < 64 * 1024:
            return out.getvalue()
        size //= 4


def send(title: str, description: str, email: str = "", with_logs: bool = True,
         with_machine: bool = True, pictures: list[bytes] | None = None, timeout: float = 120.0) -> dict:
    """Send it; ``{"id", "issue"}`` (issue: its GitHub address, or None). Raises ValueError with a
    plain reason when the site refuses it, OSError when it cannot be reached."""
    pictures = [picture(p) for p in pictures or []][:MAX_PICTURES]
    fields = {"title": title.strip(), "description": description.strip(), "email": email.strip(),
              "version": __version__, "machine": json.dumps(machine(), indent=2) if with_machine else "",
              "sender": computer.code(), "public": "1"}  # the user was told: pictures, logs and machine go on the issue
    boundary = "aertak-" + secrets.token_hex(12)
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    files = [(f"picture{n}", f"picture{n}.webp", "image/webp", p) for n, p in enumerate(pictures, 1)]
    if zipped := report(with_logs, with_machine):
        files.append(("report", "report.zip", "application/zip", zipped))
    for name, filename, kind, data in files:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                 f"Content-Type: {kind}\r\n\r\n").encode() + data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    ask = urllib.request.Request(URL, data=body, method="POST", headers={
        "Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json",
        "User-Agent": f"Aertak-Reality-Studio/{__version__}"})
    try:
        with urllib.request.urlopen(ask, timeout=timeout) as answer:
            found = json.load(answer)
    except ValueError:
        raise ValueError("The feedback site gave an answer that is not understood.") from None
    except urllib.error.HTTPError as error:
        try:
            reason = json.load(error).get("error", "")
        except ValueError:
            reason = ""
        raise ValueError({"invalid": "A title and a description are needed (and a valid email, if any).",
                          "rate": "Too many reports from here in the last hour: try again later.",
                          "report": "The logs were refused (too large?): send it without them.",
                          "picture": "A picture was refused: send it without the pictures."}
                         .get(reason, f"The feedback site answered {error.code}.")) from None
    return {"id": found.get("id", ""), "issue": found.get("issue")}
