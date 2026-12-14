"""The Aertak Reality Studio window: the explorer and the project panels around the viewer.

    start-studio.bat [project.aertak | project folder | model.ply]"""
from pathlib import Path

OPEN_AT_START = ""  # A project or file given on the command line, opened once connected.


def _path_argument(args: list[str]) -> tuple[str, list[str]]:
    """The first argument that names an existing file or folder, and the other arguments."""
    for k, arg in enumerate(args):
        if not arg.startswith("-") and Path(arg).exists() and (k == 0 or not args[k - 1].startswith("-")):
            return str(Path(arg).resolve()), args[:k] + args[k + 1:]
    return "", args


def main() -> None:
    import sys

    from aertak import config, single
    if sys.platform == "win32":  # its own taskbar button and icon, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Aertak.RealityStudio")
    if not single.first("studio"):
        print("Studio is already open", flush=True)
        single.show("studio", 20.0)
        return
    from aertak.studio.link import StudioLink
    from engine.frontend.app import main as run
    from engine.frontend.hub import TrainingHub
    global OPEN_AT_START
    OPEN_AT_START, rest = _path_argument(sys.argv[1:])
    TrainingHub.extension_type = StudioLink
    sys.argv = [sys.argv[0], "--hub", "--backend", config.gpu_api(), *rest]
    run()


