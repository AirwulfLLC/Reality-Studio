# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""A native picker that returns several folders or files (Ctrl/Shift-click): on Windows through the
shell's IFileOpenDialog with plain ctypes, on a Mac through NSOpenPanel, on Linux through zenity or kdialog.
Where none is there it returns None and callers fall back to the single-folder dialog."""
from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from ctypes import POINTER, byref, c_uint, c_void_p, c_wchar_p
from pathlib import Path

_FOS_PICKFOLDERS = 0x20
_FOS_FORCEFILESYSTEM = 0x40
_FOS_ALLOWMULTISELECT = 0x200
_FOS_PATHMUSTEXIST = 0x800
_SIGDN_FILESYSPATH = 0x80058000
_CANCELLED = 0x800704C7
_CLSCTX_INPROC_SERVER = 1


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16),
                ("d", ctypes.c_ubyte * 8)]

    def __init__(self, text: str) -> None:
        super().__init__()
        ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(text), byref(self))


def _method(obj: c_void_p, index: int, *argtypes):
    vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)(vtable[index])


def _release(obj: c_void_p) -> None:
    if obj:
        vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(vtable[2])(obj)


def _mac(title: str, start: str, several: bool, files: tuple[str, str] | None) -> list[Path] | None:
    try:
        import AppKit
        from Foundation import NSURL
    except ImportError:
        return None
    panel = AppKit.NSOpenPanel.openPanel()
    panel.setMessage_(title)  # It shows no title.
    panel.setCanChooseDirectories_(True)
    panel.setCanCreateDirectories_(files is None)
    panel.setCanChooseFiles_(files is not None)
    panel.setAllowsMultipleSelection_(several)
    if files:
        kinds = [pattern.removeprefix("*.") for pattern in files[1].split(";")]
        panel.setAllowedFileTypes_([k for kind in kinds for k in (kind, kind.upper())])
    if start and Path(start).is_dir():
        panel.setDirectoryURL_(NSURL.fileURLWithPath_(str(start)))
    if panel.runModal() != AppKit.NSModalResponseOK:
        return []
    return [Path(str(url.path())) for url in panel.URLs()]


def _linux(title: str, start: str, several: bool, files: tuple[str, str] | None) -> list[Path] | None:
    place = start if start and Path(start).is_dir() else str(Path.home())
    if program := shutil.which("zenity"):
        patterns = " ".join(p for kind in files[1].split(";") for p in (kind, kind.upper())) if files else ""
        command = [program, "--file-selection", f"--title={title}", f"--filename={place}/", "--separator=\n",
                   *(["--multiple"] if several else []),
                   *([f"--file-filter={files[0]} | {patterns}"] if files else ["--directory"])]
    elif (program := shutil.which("kdialog")) and files:
        patterns = " ".join(p for kind in files[1].split(";") for p in (kind, kind.upper()))
        command = [program, "--title", title, *(["--multiple", "--separate-output"] if several else []),
                   "--getopenfilename", place, f"{patterns} | {files[0]}"]
    else:
        return None
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return [Path(line) for line in done.stdout.splitlines() if line] if done.returncode == 0 else []


def choose_folders(title: str = "Choose photo folders", start: str = "",
                   several: bool = True, files: tuple[str, str] | None = None) -> list[Path] | None:
    """The folders picked (empty when cancelled); None when this platform has no such dialog.
    With ``files``, a name and its patterns (``"Videos", "*.mp4;*.mov"``), files of that kind instead;
    on a Mac whole folders too, as its window can offer both."""
    if sys.platform == "darwin":
        return _mac(title, start, several, files)
    if sys.platform != "win32":
        return _linux(title, start, several, files)
    ole32 = ctypes.oledll.ole32
    try:
        ole32.CoInitializeEx(None, 2)
        initialised = True
    except OSError:
        initialised = False
    dialog, items = c_void_p(), c_void_p()
    try:
        ole32.CoCreateInstance(byref(_GUID("{DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7}")), None,
                               _CLSCTX_INPROC_SERVER,
                               byref(_GUID("{D57C7288-D4AD-4768-BE02-9D969532D960}")),
                               byref(dialog))
        options = c_uint()
        _method(dialog, 10, POINTER(c_uint))(dialog, byref(options))
        _method(dialog, 9, c_uint)(dialog, options.value | (0 if files else _FOS_PICKFOLDERS) | _FOS_FORCEFILESYSTEM
                                   | (_FOS_ALLOWMULTISELECT if several else 0) | _FOS_PATHMUSTEXIST)
        if files:
            kinds = (c_wchar_p * 2)(*files)  # One COMDLG_FILTERSPEC: a name and its patterns.
            _method(dialog, 4, c_uint, c_void_p)(dialog, 1, ctypes.cast(kinds, c_void_p))
        if start and Path(start).is_dir():
            place = c_void_p()
            ctypes.oledll.shell32.SHCreateItemFromParsingName(
                c_wchar_p(str(Path(start))), None,
                byref(_GUID("{43826D1E-E718-42EE-BC55-A1E261C37BFE}")), byref(place))
            _method(dialog, 12, c_void_p)(dialog, place)
            _release(place)
        _method(dialog, 17, c_wchar_p)(dialog, title)
        try:
            _method(dialog, 3, c_void_p)(dialog, None)
        except OSError as error:
            if (error.winerror or 0) & 0xFFFFFFFF == _CANCELLED:
                return []
            raise
        _method(dialog, 27, POINTER(c_void_p))(dialog, byref(items))
        count = c_uint()
        _method(items, 7, POINTER(c_uint))(items, byref(count))
        folders = []
        for i in range(count.value):
            item, text = c_void_p(), c_wchar_p()
            _method(items, 8, c_uint, POINTER(c_void_p))(items, i, byref(item))
            try:
                _method(item, 5, c_uint, POINTER(c_wchar_p))(item, _SIGDN_FILESYSPATH, byref(text))
                folders.append(Path(text.value))
                ole32.CoTaskMemFree(text)
            finally:
                _release(item)
        return folders
    finally:
        _release(items)
        _release(dialog)
        if initialised:
            ole32.CoUninitialize()
