"""This computer's code: in every log, and on its feedback, to keep what comes from one computer together."""
from __future__ import annotations

import hashlib
import os
import secrets
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def code() -> str:
    """``PC-`` and 8 characters, always the same here: a one-way hash of the system's own random id, so it
    tells nothing about the computer. Without one, of a random id kept in Aertak's folder."""
    own = ""
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
                own = str(winreg.QueryValueEx(k, "MachineGuid")[0])
        else:
            own = Path("/etc/machine-id").read_text(encoding="ascii").strip()
    except (OSError, ValueError):
        pass
    if not own:
        kept = Path(os.environ.get("AERTAK_HOME") or Path.home() / ".aertak") / "computer"
        try:
            own = kept.read_text(encoding="ascii")
        except (OSError, ValueError):
            own = secrets.token_hex(16)
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                kept.write_text(own, encoding="ascii")
            except OSError:
                pass
    return "PC-" + hashlib.sha256(f"aertak feedback {own}".encode()).hexdigest()[:8].upper()
