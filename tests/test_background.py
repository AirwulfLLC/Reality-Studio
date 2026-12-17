"""Running without a window: the Mac's icon, the program that keeps it, and Studio's way there."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from aertak import menubar
from aertak.client import ServiceError
from aertak.tray import MenuBar


class Service:
    """Answers as the service does."""

    def __init__(self, **now) -> None:
        self.now = {"pid": 7, "web_on": True, "runs": [], "busy": False, "up": True, **now}
        self.sent: list[tuple] = []

    def call(self, _method, path, timeout=0.0):
        if not self.now["up"]:
            raise ConnectionError("gone")
        return {"/ping": {"pid": self.now["pid"], "busy": self.now["busy"]},
                "/settings": {"web_on": self.now["web_on"], "address": "http://10.0.0.2:8870"},
                "/runs": self.now["runs"]}[path]

    def get(self, path):
        return self.call("GET", path)

    def patch(self, path, **body):
        self.sent.append((path, body))
        self.now["web_on"] = body["web"] and self.now.get("starts", True)
        return {"web_on": self.now["web_on"], "web_error": "port in use", "address": "http://10.0.0.2:8870"}

    def post(self, path, **body):
        self.sent.append((path, body))


def test_the_icon_says_what_runs():
    step = {"title": "Train model", "state": "running", "fraction": 0.414}
    runs = [{"state": "done", "project_name": "Old", "steps": []},
            {"state": "running", "project_name": "Roof", "steps": [{**step, "state": "done"}, step]}]
    assert menubar.doing(runs) == "Roof: Train model 41%"
    assert menubar.doing(runs[:1]) == menubar.doing([]) == "Ready"


def test_the_icon_goes_with_its_service():
    service = Service()
    watch = menubar.Watch(7, service)
    assert watch.look() and watch.address.endswith(":8870")
    service.now["up"] = False
    assert [watch.look() for _ in range(menubar.MISSES)] == [True] * (menubar.MISSES - 1) + [False]
    service.now["up"] = True
    assert watch.look()
    assert not menubar.Watch(8, service).look()         # another service has its own icon
    service.now["web_on"] = False
    assert not watch.look()


def test_stop_also_turns_the_web_pages_off():
    service = Service()
    menubar.Watch(7, service).stop()
    assert service.sent == [("/settings", {"web": False}), ("/shutdown", {})]


def test_studio_opens_as_the_app(monkeypatch):
    monkeypatch.delenv("AERTAK_HOME", raising=False)
    inside = Path("/Applications/Aertak Reality Studio.app/Contents/Resources/app/src/aertak/menubar.py")
    assert menubar.studio_command(inside) == ["open", str(inside.parents[5])]
    assert inside.parents[5].name == "Aertak Reality Studio.app"
    monkeypatch.setenv("AERTAK_HOME", "/tmp/a")
    assert menubar.studio_command(inside)[1:3] == ["--env", "AERTAK_HOME=/tmp/a"]
    assert menubar.studio_command(Path("/home/me/aertak/src/aertak/menubar.py"))[-1] == "aertak.studio"


def _until(what, seconds=15.0):
    until = time.time() + seconds
    while not what():
        assert time.time() < until
        time.sleep(0.02)


@pytest.mark.parametrize("ends_with, again", [(0, True), (1, False)])
def test_one_icon_while_the_web_pages_are_on(tmp_path, ends_with, again):
    log = tmp_path / "starts"
    code = ("import sys, time, pathlib; log = pathlib.Path(sys.argv[1]); n = log.stat().st_size if log.exists() else 0; "
            f"log.open('a').write('x'); n or sys.exit({ends_with}); time.sleep(60)")
    service = SimpleNamespace(web=None)
    keeper = MenuBar(service, [sys.executable, "-c", code, str(log)], every=0.02, patience=0.2)
    try:
        time.sleep(0.2)
        assert keeper.program is None
        service.web = object()
        if again:               # it saw the pages off for a moment: shown again
            _until(lambda: log.exists() and log.stat().st_size == 2)
            time.sleep(0.5)
            assert log.stat().st_size == 2 and keeper.program.poll() is None
            program = keeper.program
            service.web = None
            _until(lambda: keeper.program is None)
            _until(lambda: program.poll() is not None)
        else:                   # it cannot be shown here: not tried for ever
            _until(lambda: keeper.program is not None and keeper.program.poll() == 1)
            time.sleep(0.5)
            assert log.stat().st_size == 1
    finally:
        keeper.close()


def test_stop_is_not_cut_off(tmp_path):
    """The icon turns the web pages off, then tells the service to stop: it is not ended in between."""
    told = tmp_path / "told"
    code = "import sys, time, pathlib; pathlib.Path(sys.argv[1]).touch(); time.sleep(1); pathlib.Path(sys.argv[2]).touch()"
    service = SimpleNamespace(web=object())
    keeper = MenuBar(service, [sys.executable, "-c", code, str(tmp_path / "up"), str(told)], every=0.02)
    try:
        _until((tmp_path / "up").exists)
        service.web = None
        _until(lambda: keeper.program is None)
        assert told.exists()
    finally:
        keeper.close()


def test_pages_that_are_on_are_not_started_again(monkeypatch):
    from aertak.studio import link as module
    monkeypatch.setattr(module.webbrowser, "open", lambda _url: None)
    service = Service(web_on=True)
    link = SimpleNamespace(ask=lambda what: what(service), settings={},
                           hub=SimpleNamespace(app=SimpleNamespace(_viewer=SimpleNamespace(stop=lambda: None))))
    module.StudioLink.run_in_background(link)
    assert service.sent == []


@pytest.mark.parametrize("starts", [True, False])
def test_studio_closes_only_when_the_web_pages_are_on(monkeypatch, starts):
    from aertak.studio import link as module
    opened, closed, service = [], [], Service(web_on=False, starts=starts)
    monkeypatch.setattr(module.webbrowser, "open", opened.append)
    link = SimpleNamespace(ask=lambda what: what(service), settings={},
                           hub=SimpleNamespace(app=SimpleNamespace(_viewer=SimpleNamespace(stop=lambda: closed.append(1)))))
    if starts:
        module.StudioLink.run_in_background(link, "a long password")
        assert service.sent[0] == ("/users", {"name": "admin", "password": "a long password"})
        assert opened == ["http://127.0.0.1:8870"] and closed
    else:
        with pytest.raises(ServiceError, match="port in use"):
            module.StudioLink.run_in_background(link)
        assert not opened and not closed and service.sent == [("/settings", {"web": True})]


def test_the_dialog_asks_for_a_password_once(monkeypatch):
    imgui = pytest.importorskip("imgui_bundle").imgui
    from aertak.studio.ui import StudioPanels
    from engine.frontend.viewer.ui.studio import StudioUI
    context = imgui.create_context()
    imgui.set_current_context(context)
    try:
        io = imgui.get_io()
        io.display_size = imgui.ImVec2(960, 540)
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures.value
        io.set_ini_filename("")
        st = SimpleNamespace(scale=1.0, font_bold=None, font_regular=None, font_size=13)
        for name in ("_primary_button", "_button", "_dim", "_colored"):
            setattr(st, name, getattr(StudioUI, name).__get__(st))
        ready = []
        monkeypatch.setattr(st, "_primary_button", lambda _w, enabled, **_k: ready.append(enabled))
        link = SimpleNamespace(settings={"users": []}, ask_live=lambda: False)
        ui = StudioPanels(link)

        def shown(users, **typed):
            link.settings = {"users": users}
            ui._dialog = {"kind": "background", "pw": "", "pw2": "", **typed}
            for _ in range(3):
                imgui.new_frame()
                ui._dialogs(st)
                imgui.render()
            return ready[-1]
        assert not shown([])
        assert not shown([], pw="short", pw2="short")
        assert not shown([], pw="long enough", pw2="not the same")
        assert shown([], pw="long enough", pw2="long enough")
        assert shown(["admin"])
    finally:
        imgui.destroy_context(context)
