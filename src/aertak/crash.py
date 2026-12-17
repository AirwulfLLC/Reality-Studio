"""The window shown when Studio stops with an error: what happened, in plain words, its code and its log.

    python -m aertak.crash <exit code> [other log]
    python -m aertak.crash --after <process> <other log>    only if that Studio did not end cleanly (the Mac app)"""
from __future__ import annotations

import json
import os
import re
import sys
import tkinter as tk
from pathlib import Path

from aertak import APP_NAME, config

GROUND, PANEL, RAISED, TEXT, DIM = "#17191d", "#202329", "#2a2e36", "#e6e8ec", "#9aa2ae"
BLUE, RED = "#4c8dff", "#ff8a8a"
BUTTON_TEXT = "systemButtonText" if sys.platform == "darwin" else "#ffffff"  # Mac buttons keep their own colour.
GPU_ADVICE = ("This usually comes from the graphics system. Install the latest macOS update and restart the Mac."
              if sys.platform == "darwin" else
              "This usually comes from the graphics driver. Update it from the GPU maker's site "
              "(NVIDIA, AMD or Intel), or start Studio on the other graphics API with the button below.")
# Windows exit codes: what each means, and whether it points at the GPU.
CODES = {
    0xC0000005: ("Studio crashed in native code (an access violation).", True),
    0xC000001D: ("The processor met an instruction it does not support.", False),
    0xC0000017: ("Windows ran out of memory.", False),
    0xC00000FD: ("Studio ran out of stack space (a stack overflow).", False),
    0xC0000409: ("A native library stopped Studio on purpose after an internal error.", True),
    0xC0000374: ("Studio's memory was damaged (a heap corruption).", True),
    0xE06D7363: ("A native library raised an error it did not handle.", True),
    0x887A0005: ("The GPU was removed or reset by Windows (device removed).", True),
    0x887A0006: ("The GPU stopped responding (device hung).", True),
    0xFFFFFFFF: ("Studio was closed by another program.", False),
}
GPU_WORDS = ("compute\\gpu.py", "compute/gpu.py", "slangpy", "vulkan", "d3d12", "metal", "device lost", "device_lost",
             "device removed", "vk_error", "dxgi_error")


def logs() -> Path:
    return config.work_dir() / "logs"


def find_log() -> Path | None:
    """The session that did not end cleanly, else the newest log."""
    try:
        found = Path(json.loads((logs() / "session.running").read_text(encoding="utf-8"))["log"])
        if found.is_file():
            return found
    except (OSError, ValueError, KeyError, TypeError):
        pass
    newest = sorted(logs().glob("aertak_*.log"), key=lambda p: p.stat().st_mtime)
    return newest[-1] if newest else None


def stopped(pid: int, other: Path) -> bool:
    """Whether the Studio that ran as ``pid`` crashed: its session is still marked as running, or it never began one
    and its output ends in an error."""
    try:
        return json.loads((logs() / "session.running").read_text(encoding="utf-8"))["pid"] == pid
    except (OSError, ValueError, KeyError, TypeError):
        text = tail(other)
        return "[diagnostics]" not in text and bool(last_error(text))


def tail(path: Path | None, lines: int = 160) -> str:
    if path is None:
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def last_error(text: str) -> str:
    """The last error the log names: a reported ``[error]`` line or a traceback's last line."""
    found = ""
    for line in text.splitlines():
        s = line.strip()
        if "[error]" in s:
            found = s.split("[error]", 1)[1].strip()
        elif re.match(r"^([A-Za-z_][\w.]*)(Error|Exception|Exit)\b.*", line) and not line.startswith(" "):
            found = s
    return found


def describe(code: int, text: str) -> tuple[str, str, bool]:
    """``(what happened, what to do, whether the GPU is the likely cause)``."""
    code &= 0xFFFFFFFF
    lowered = text.lower()
    gpu_named = any(w in lowered for w in GPU_WORDS)
    if code in CODES:
        what, gpu = CODES[code]
        gpu = gpu and (gpu_named or code in (0xC0000005, 0x887A0005, 0x887A0006))
        if code == 0xFFFFFFFF:
            return what, "Start it again.", False
        if gpu:
            return what, GPU_ADVICE, True
        return what, "Start Studio again. If it happens again, send the details below with a bug report.", False
    error = last_error(text)
    if "MemoryError" in error or "out of memory" in lowered:
        return (f"Studio ran out of memory. {error}".strip(),
                "Close other programs, or lower the model's size in the training settings.", False)
    if error:
        gpu = gpu_named and any(w in error.lower() for w in GPU_WORDS)
        return error, GPU_ADVICE if gpu else "If it happens again, send the details below with a bug report.", gpu
    return "Studio stopped with an error.", "If it happens again, send the details below with a bug report.", gpu_named


def gpus() -> list[str]:
    """The GPUs either graphics API can use, listed by a separate process (a broken driver may crash it)."""
    import subprocess
    probe = ("import json; from engine.backend.compute.device import adapters; "
             "print(json.dumps(sorted({a.name for api in ('vulkan', 'd3d12') for a in adapters(api)})))")
    try:
        done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=60,
                              cwd=str(config.work_dir()), creationflags=0x08000000 if os.name == "nt" else 0)
        return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else []
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return []


def code_text(code: int | None) -> str:
    if code is None:
        return "not known"
    code &= 0xFFFFFFFF
    return f"0x{code:08X}" if code > 0xFFFF else str(code)


class Window:
    def __init__(self, master: tk.Misc | None, code: int | None, other: Path | None = None) -> None:
        self.log = find_log()
        text = tail(self.log)
        if other is not None and not text.strip():
            self.log, text = other, tail(other)
        self.what, self.advice, gpu = describe(1 if code is None else code, text)
        self.code = code
        whole = tail(self.log, 1_000_000)
        gpu_line = next((ln.split("GPU:", 1)[1].strip() for ln in whole.splitlines() if "[diagnostics] GPU:" in ln), "")
        self.details = "\n".join([f"{APP_NAME} stopped: {self.what}", f"Exit code: {code_text(code)}",
                                  *([f"GPU: {gpu_line}"] if gpu_line else []),
                                  f"Log: {self.log or 'none'}", "", text])
        try:
            (logs() / "session.running").unlink()  # Shown now: the next start need not say it again.
        except OSError:
            pass

        self.own = master is None
        self.top = top = tk.Tk() if master is None else tk.Toplevel(master)
        top.title(f"{APP_NAME} stopped")
        top.configure(bg=GROUND, padx=24, pady=20)
        top.minsize(620, 420)
        tk.Label(top, text="Studio stopped unexpectedly", font=("Segoe UI Semibold", 15), bg=GROUND,
                 fg=TEXT).pack(anchor="w")
        tk.Label(top, text=self.what, font=("Segoe UI", 10), bg=GROUND, fg=RED, wraplength=640,
                 justify="left").pack(anchor="w", pady=(8, 0))
        tk.Label(top, text=self.advice, font=("Segoe UI", 10), bg=GROUND, fg=TEXT, wraplength=640,
                 justify="left").pack(anchor="w", pady=(6, 0))
        facts = "   ·   ".join([*([f"Error code {code_text(code)}"] if code is not None else []),
                                *([f"GPU: {gpu_line}"] if gpu_line else [])])
        tk.Label(top, text=facts, font=("Segoe UI", 9), bg=GROUND, fg=DIM).pack(anchor="w", pady=(8, 0))
        tk.Label(top, text=f"Log: {self.log}" if self.log else "No log was written.", font=("Segoe UI", 9),
                 bg=GROUND, fg=DIM, wraplength=640, justify="left").pack(anchor="w")

        row = tk.Frame(top, bg=GROUND)
        row.pack(side="bottom", fill="x", pady=(12, 0))
        self.said = tk.Label(row, text="", font=("Segoe UI", 9), bg=GROUND, fg=DIM)
        self._button(row, "Close", RAISED, self.close).pack(side="right")
        self._button(row, "Open the logs folder", RAISED, self.open_logs).pack(side="right", padx=8)
        self._button(row, "Copy details", BLUE, self.copy).pack(side="right")
        if gpu:
            from aertak import gpucheck
            others = [a for a in gpucheck.ORDER if a != config.gpu_api()]
            if others:
                other_api = others[0]
                name = gpucheck.NAMES[other_api]
                self._button(row, f"Use {name} next time", RAISED, lambda: self.switch(other_api, name)).pack(
                    side="left")
        self.said.pack(side="left", padx=8)
        names = gpus() if gpu else []
        if len(names) > 1:
            pick = tk.Frame(top, bg=GROUND)
            pick.pack(side="bottom", fill="x", pady=(10, 0))
            tk.Label(pick, text="Run on the GPU", font=("Segoe UI", 10), bg=GROUND, fg=TEXT).pack(side="left")
            chosen = tk.StringVar(value=config.settings().get("gpu") or "Automatic")
            menu = tk.OptionMenu(pick, chosen, "Automatic", *names,
                                 command=lambda v: self.choose("" if v == "Automatic" else v))
            menu.configure(bg=RAISED, fg=TEXT, activebackground=RAISED, activeforeground=TEXT, relief="flat",
                           highlightthickness=0, font=("Segoe UI", 10))
            menu.pack(side="left", padx=8)

        box = tk.Frame(top, bg=PANEL)
        box.pack(fill="both", expand=True, pady=(12, 0))
        bar = tk.Scrollbar(box)
        bar.pack(side="right", fill="y")
        view = tk.Text(box, height=14, wrap="none", font=("Consolas", 9), bg=PANEL, fg=TEXT, relief="flat",
                       yscrollcommand=bar.set, padx=8, pady=6)
        view.insert("1.0", text or "The log is empty.")
        view.configure(state="disabled")
        view.yview_moveto(1.0)
        view.pack(side="left", fill="both", expand=True)
        bar.configure(command=view.yview)
        top.protocol("WM_DELETE_WINDOW", self.close)
        top.lift()
        top.focus_force()

    def _button(self, parent, text, colour, act):
        return tk.Button(parent, text=text, command=act, font=("Segoe UI Semibold", 10), bg=colour, fg=BUTTON_TEXT,
                         activebackground=colour, activeforeground="#ffffff", relief="flat", bd=0, padx=12,
                         pady=6, cursor="hand2")

    def copy(self) -> None:
        self.top.clipboard_clear()
        self.top.clipboard_append(self.details)
        self.said.configure(text="Copied.")

    def open_logs(self) -> None:
        folder = self.log.parent if self.log else logs()
        if os.name == "nt":
            os.startfile(str(folder))  # noqa: S606 - a local folder
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])

    def switch(self, api: str, name: str) -> None:
        config.change(gpu_api=api)
        self.said.configure(text=f"Studio starts on {name} from now on.")

    def choose(self, name: str) -> None:
        config.change(gpu=name)
        self.said.configure(text=f"Studio runs on {name or 'the automatic choice'} from now on.")

    def close(self) -> None:
        self.top.destroy()


def main() -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    if sys.argv[1:2] == ["--after"]:
        other = Path(sys.argv[3])
        if stopped(int(sys.argv[2]), other):
            Window(None, None, other).top.mainloop()
        return
    code = int(sys.argv[1], 0) if len(sys.argv) > 1 else 1
    other = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    Window(None, code, other).top.mainloop()


if __name__ == "__main__":
    main()
