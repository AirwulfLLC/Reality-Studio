"""Feedback to the developer: a title and a description (posted as a public GitHub issue) and, if
the user wants, a zip of the recent logs and this machine's description (sent privately)."""
from __future__ import annotations

import io
import json
import os
import platform
import secrets
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

from aertak import __version__, config, crash

URL = os.environ.get("AERTAK_FEEDBACK_URL", "https://studio.aertak.com/api/feedback.php")
LOG_BYTES = 2 * 1024 * 1024  # of each log, its end
MAX_ZIP = 8 * 1024 * 1024  # what the site takes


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
            "cpu": _cpu(), "cores": os.cpu_count(), "memory_gb": _memory_gb(), "gpus": list(_gpus()),
            "graphics_api": s.get("gpu_api") or "", "gpu": s.get("gpu") or "", "free_disk_gb": free}


def logs() -> list[Path]:
    """The latest session's logs: its own (the one that did not end cleanly, if any, else the newest),
    Studio's (rewritten at each start) and the service's (only its last start is sent)."""
    return [p for p in (crash.find_log(), config.HOME / "studio.log", config.HOME / "service.log")
            if p is not None and p.is_file()]


def _tail(path: Path, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - size))
        data = f.read()
    if path.name == "service.log":  # written to by every start: keep the last one
        start = data.rfind(b"[service] started")
        data = data[start:] if start >= 0 else data
    return data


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
            for path in logs() if with_logs else []:
                try:
                    z.writestr(path.name, _tail(path, size))
                except OSError:
                    pass
        if out.tell() <= MAX_ZIP or size < 64 * 1024:
            return out.getvalue()
        size //= 4


def send(title: str, description: str, email: str = "", with_logs: bool = True,
         with_machine: bool = True, timeout: float = 60.0) -> dict:
    """Send it; ``{"id", "issue"}`` (issue: its GitHub address, or None). Raises ValueError with a
    plain reason when the site refuses it, OSError when it cannot be reached."""
    fields = {"title": title.strip(), "description": description.strip(), "email": email.strip(),
              "version": __version__, "machine": json.dumps(machine(), indent=2) if with_machine else ""}
    boundary = "aertak-" + secrets.token_hex(12)
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    zipped = report(with_logs, with_machine)
    if zipped:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="report"; filename="report.zip"\r\n'
                 "Content-Type: application/zip\r\n\r\n").encode() + zipped + b"\r\n"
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
                          "report": "The logs were refused (too large?): send it without them."}
                         .get(reason, f"The feedback site answered {error.code}.")) from None
    return {"id": found.get("id", ""), "issue": found.get("issue")}
