"""Is a newer version out? One look at the GitHub releases, at most once a day.

    python -m aertak.update      a small window: check, download the installer and run it

Off in the preferences (``update_check``), or with AERTAK_NO_UPDATE_CHECK=1: never look.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

from aertak import APP_NAME, __version__, config

REPO = "MiroRavaProj/Aertak-Reality-Studio"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
PAGE = f"https://github.com/{REPO}/releases/latest"
DAY = 24 * 3600
ROOT = Path(__file__).resolve().parents[2]
NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def parse(version: str) -> tuple[int, ...]:
    """'v1.2.3' or '1.2.3-beta' -> (1, 2, 3)."""
    return tuple(int(n) for n in re.findall(r"\d+", version.split("-")[0].split("+")[0]))


def newer(version: str, than: str | None = None) -> bool:
    return parse(version) > parse(than or __version__)


def enabled() -> bool:
    return not os.environ.get("AERTAK_NO_UPDATE_CHECK") and bool(config.settings()["update_check"])


def offer(found: dict | None) -> bool:
    """Whether to ask the user to install ``found`` now: at most once a day for each version,
    so that the start window and Studio do not both ask. Records the asking."""
    if not found:
        return False
    cache = config.HOME / "asked.json"
    asked = config.read_json(cache)
    if (isinstance(asked, dict) and asked.get("version") == found["version"]
            and time.time() - asked.get("at", 0) < DAY):
        return False
    config.write_json(cache, {"version": found["version"], "at": time.time()})
    return True


def offer_in_background() -> None:
    """Look (at most once a day) and, when a newer version is out, open the update window."""
    import threading

    def look():
        if enabled() and offer(check()):
            open_window()
    threading.Thread(target=look, daemon=True, name="aertak-update").start()


def installed() -> bool:
    """Put here by the installer, which can then replace it in place."""
    return (ROOT / "Uninstall.exe").is_file()


def runtime_id() -> str | None:
    """The installed runtime's ID, written by installer/build.py."""
    try:
        return (ROOT / "runtime" / "id.txt").read_text(encoding="ascii").strip()
    except OSError:
        return None


def _asset(asset: dict | None) -> dict:
    if asset is None:
        return {"installer": None, "size": None, "sha256": None}
    return {"installer": asset["browser_download_url"], "size": asset["size"],
            "sha256": (asset.get("digest") or "").removeprefix("sha256:") or None}


def release(data: dict) -> dict:
    """The parts of a GitHub release that matter here: the full installer and the code-only update."""
    assets = data.get("assets", [])
    setup = next((a for a in assets if re.search(r"-Setup-[^/]*\.exe$", a["name"])), None)
    code = next((a for a in assets if re.search(r"-Update-[^/]*-r[0-9a-f]+\.exe$", a["name"])), None)
    found = {"version": data["tag_name"].lstrip("vV"), "page": data.get("html_url") or PAGE, **_asset(setup)}
    if code:
        found["code"] = {**_asset(code), "runtime": re.search(r"-r([0-9a-f]+)\.exe$", code["name"]).group(1)}
    return found


def pick(found: dict) -> dict:
    """The download for this copy: only the code when its runtime is still the one the release uses."""
    code = found.get("code")
    if code and code["installer"] and code["runtime"] == runtime_id():
        return {**found, **code, "small": True}
    return {**found, "small": False}


def latest(timeout: float = 6.0) -> dict:
    ask = urllib.request.Request(LATEST, headers={"Accept": "application/vnd.github+json",
                                                  "User-Agent": "Aertak-Reality-Studio"})
    with urllib.request.urlopen(ask, timeout=timeout) as answer:
        return release(json.load(answer))


def check(force: bool = False, quiet: bool = True) -> dict | None:
    """The newer release, or None; the last day's answer stands unless forced. Not quiet: raises when offline."""
    cache = config.HOME / "update.json"
    found = config.read_json(cache)
    if force or not isinstance(found, dict) or time.time() - found.get("at", 0) > DAY:
        try:
            found = {"at": time.time(), **latest()}
        except (OSError, ValueError, KeyError, TypeError):
            if quiet:
                return None
            raise
        config.HOME.mkdir(parents=True, exist_ok=True)
        config.write_json(cache, found)
    return pick(found) if newer(found["version"]) else None


def download(found: dict, progress=None) -> Path:
    """The installer, checked against the release's SHA-256 when GitHub gives one."""
    target = Path(tempfile.gettempdir()) / Path(urllib.parse.urlparse(found["installer"]).path).name
    part = target.with_suffix(".part")
    digest = hashlib.sha256()
    ask = urllib.request.Request(found["installer"], headers={"User-Agent": "Aertak-Reality-Studio"})
    with urllib.request.urlopen(ask, timeout=30) as answer, open(part, "wb") as out:
        total, done = int(answer.headers.get("Content-Length") or found.get("size") or 0), 0
        while block := answer.read(1 << 20):
            out.write(block)
            digest.update(block)
            done += len(block)
            if progress:
                progress(done, total)
    if found.get("sha256") and digest.hexdigest() != found["sha256"].lower():
        part.unlink(missing_ok=True)
        raise OSError("The download is damaged: its checksum differs. Try again later.")
    os.replace(part, target)
    return target


def open_window() -> None:
    """The update window, beside whatever runs now."""
    python = Path(sys.executable)
    windowless = python.with_name("pythonw.exe")
    subprocess.Popen([str(windowless if windowless.is_file() else python), "-m", "aertak.update"], cwd=str(config.work_dir()),
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     creationflags=NO_WINDOW)


class Window:
    def __init__(self) -> None:
        import threading
        import tkinter as tk
        from tkinter import ttk

        from aertak.start import BLUE, DIM, GROUND, RAISED, TEXT
        from aertak.tray import icon
        self.tk, self.threading = tk, threading
        self.root = root = tk.Tk()
        root.title(f"{APP_NAME}: updates")
        root.iconbitmap(default=str(icon()))
        root.configure(bg=GROUND, padx=28, pady=22)
        root.resizable(False, False)
        tk.Label(root, text="Updates", font=("Segoe UI Semibold", 15), bg=GROUND, fg=TEXT).pack(anchor="w")
        self.words = tk.Label(root, text="Looking for a newer version", font=("Segoe UI", 10), bg=GROUND, fg=TEXT,
                              wraplength=400, justify="left")
        self.words.pack(anchor="w", pady=(6, 12))
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("A.Horizontal.TProgressbar", troughcolor=RAISED, background=BLUE, bordercolor=GROUND,
                        lightcolor=BLUE, darkcolor=BLUE)
        self.bar = ttk.Progressbar(root, length=400, style="A.Horizontal.TProgressbar", maximum=1.0)
        self.row = tk.Frame(root, bg=GROUND)
        self.row.pack(anchor="w")
        self.dim, self.blue, self.raised = DIM, BLUE, RAISED
        self.found: dict | None = None
        self.state: tuple | None = None
        threading.Thread(target=self._look, daemon=True).start()
        root.after(100, self._tick)

    def _button(self, text, colour, act):
        b = self.tk.Button(self.row, text=text, command=act, font=("Segoe UI Semibold", 10), bg=colour, fg="#ffffff",
                           activebackground=colour, activeforeground="#ffffff", relief="flat", bd=0, padx=14,
                           pady=7, cursor="hand2")
        b.pack(side="left", padx=(0, 8))
        return b

    def _look(self) -> None:
        try:
            self.state = ("found", check(force=True, quiet=False))
        except Exception as error:
            self.state = ("error", str(error))

    def _tick(self) -> None:
        state, self.state = self.state, None
        if state:
            getattr(self, "_" + state[0])(*state[1:])
        self.root.after(100, self._tick)

    def _clear(self) -> None:
        for child in self.row.winfo_children():
            child.destroy()

    def _found(self, found: dict | None) -> None:
        self._clear()
        if found is None:
            self.words.configure(text=f"You have the latest version, {__version__}.")
            self._button("Close", self.raised, self.root.destroy)
            return
        self.found = found
        size = f" ({found['size'] / 1e6:.0f} MB)" if found.get("size") else ""
        self.words.configure(text=f"Version {found['version']} is available{size}. You have {__version__}.\n\n"
                                  "Your projects and settings are kept.")
        if installed() and found.get("installer"):
            self._button("Update now", self.blue, self.start)
        else:
            import webbrowser
            self._button("Open the download page", self.blue, lambda: webbrowser.open(found["page"]))
        self._button("Later", self.raised, self.root.destroy)

    def start(self) -> None:
        self._clear()
        self.bar.pack(anchor="w", before=self.row, pady=(0, 12))
        self.words.configure(text=f"Downloading version {self.found['version']}")

        def fetch():
            try:
                path = download(self.found, lambda done, total: setattr(self, "state", ("progress", done, total)))
                self.state = ("ready", path)
            except Exception as error:
                self.state = ("error", str(error))
        self.threading.Thread(target=fetch, daemon=True).start()

    def _progress(self, done: int, total: int) -> None:
        self.bar.configure(value=done / total if total else 0)
        self.words.configure(text=f"Downloading version {self.found['version']}: {done / 1e6:.0f} of "
                                  f"{total / 1e6:.0f} MB")

    def _ready(self, path: Path) -> None:
        try:
            # The shell, not CreateProcess, so Windows can ask for the installer's admin rights.
            os.startfile(str(path), "open", "/update", str(path.parent))  # noqa: S606
        except OSError as error:  # Admin rights refused.
            self._error(f"the installer did not start ({error.strerror or error})")
            return
        self.root.destroy()

    def _error(self, text: str) -> None:
        self._clear()
        self.bar.pack_forget()
        self.words.configure(text=f"Could not check for updates: {text}")
        self._button("Close", self.raised, self.root.destroy)


def main() -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    Window().root.mainloop()


if __name__ == "__main__":
    main()
