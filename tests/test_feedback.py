from __future__ import annotations

import email
import io
import json
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from aertak import config, crash, feedback
from engine import computer


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A stand-in for aertak.com/api/feedback.php: keeps what it gets, answers like it."""
    got, answer = [], {"status": 200, "body": {"ok": True, "id": "x1", "issue": "https://github.com/i/1"}}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            got.append(email.message_from_bytes(
                f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + data))
            body = json.dumps(answer["body"]).encode()
            self.send_response(answer["status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(feedback, "URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(crash, "logs", lambda: tmp_path / "logs")
    monkeypatch.setattr(feedback, "_gpus", lambda: ("A GPU",))
    (tmp_path / "logs").mkdir()
    for k in range(5):
        (tmp_path / "logs" / f"aertak_2026121{k}_000000.log").write_text(f"session {k}\n" * 10)
        __import__("os").utime(tmp_path / "logs" / f"aertak_2026121{k}_000000.log", (k * 100, k * 100))
    (tmp_path / "service.log").write_bytes(b"[service] started, process 1\nold\n[service] started, process 2\nnew\n")
    yield got, answer
    server.shutdown()


def _fields(message) -> dict:
    return {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.get_payload()}


def test_feedback_sends_the_text_and_what_the_user_ticked(site):
    got, _ = site
    assert feedback.send("It froze", "During matching.", "me@example.com") == {"id": "x1", "issue": "https://github.com/i/1"}
    sent = _fields(got[0])
    assert sent["title"] == b"It froze" and sent["description"] == b"During matching."
    assert json.loads(sent["machine"])["gpus"] == ["A GPU"]
    zipped = zipfile.ZipFile(io.BytesIO(sent["report"]))
    assert sorted(zipped.namelist()) == ["aertak_20261214_000000.log", "machine.json", "service.log"]  # the latest session
    assert zipped.read("service.log") == b"[service] started, process 2\nnew\n"
    feedback.send("Idea", "More views.", with_logs=False, with_machine=False)
    sent = _fields(got[1])
    assert "report" not in sent and sent["machine"] == b""


def test_a_refusal_comes_back_in_plain_words(site):
    _, answer = site
    answer.update(status=429, body={"ok": False, "error": "rate"})
    with pytest.raises(ValueError, match="Too many"):
        feedback.send("t", "d")


def test_a_large_log_is_cut_to_fit(site, tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "MAX_ZIP", 200_000)
    (tmp_path / "logs" / "aertak_20261219_000000.log").write_bytes(__import__("os").urandom(3_000_000))
    zipped = feedback.report(True, False)
    assert len(zipped) <= 200_000


def _image(kind: str, size=(40, 30), **more) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(out, kind, **more)
    return out.getvalue()


def test_pictures_go_as_webp_without_their_metadata(site):
    got, _ = site
    exif = Image.Exif()
    exif[0x010F] = "A camera"
    feedback.send("t", "d", pictures=[_image("JPEG", (4000, 3000), exif=exif), _image("PNG")], with_logs=False)
    sent = _fields(got[0])
    assert sent["public"] == b"1"
    assert re.fullmatch("PC-[0-9A-F]{8}", sent["sender"].decode()) and sent["sender"].decode() == computer.code()
    for name, size in (("picture1", (2560, 1920)), ("picture2", (40, 30))):
        with Image.open(io.BytesIO(sent[name])) as image:
            assert image.format == "WEBP" and image.size == size and not image.getexif()
    assert feedback.picture(sent["picture2"]) == sent["picture2"]  # already done: left as it is
    with pytest.raises(ValueError, match="not a picture"):
        feedback.picture(b"hello")


def test_a_noisy_picture_is_made_small_enough():
    noise = Image.frombytes("RGB", (2600, 2600), __import__("os").urandom(2600 * 2600 * 3))
    out = io.BytesIO()
    noise.save(out, "PNG", compress_level=0)
    assert len(feedback.picture(out.getvalue())) <= feedback.MAX_PICTURE


def test_public_logs_name_no_account_and_no_keys(site, tmp_path):
    (tmp_path / "service.log").write_text(
        "[service] started\nopen C:\\Users\\Mario Rossi\\Documents\\a.jpg and 'C:\\\\Users\\\\mario\\\\b.jpg', /home/mario/c\n"
        "GET /s/abcDEF123456/view?token=abcdef123456 Authorization: Bearer abcdef123456\nD:\\Photos\\wall.jpg", "utf-8")
    log = zipfile.ZipFile(io.BytesIO(feedback.report(True, False))).read("service.log").decode()
    assert "ario" not in log and "abc" not in log.lower()
    assert "Documents\\a.jpg" in log and "/c" in log and "D:\\Photos\\wall.jpg" in log


def test_the_log_of_the_step_that_failed_goes_too(site, tmp_path):
    for name in ("gs-1", "gs-2"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "log.txt").write_text(f"FAILED: {name}\n")

    def run(n, state, error=""):
        return {"id": f"r{n}", "state": state, "started": float(n), "preset": "fast-gs", "error": error, "steps": [
            {"title": "Train model", "item": f"gs-{n}", "state": state, "fraction": 0.5, "seconds": 9.0,
             "detail": "tile 2 of 2", "log": str(tmp_path / f"gs-{n}" / "log.txt")}]}
    queued = {"id": "r3", "state": "queued", "steps": []}
    (tmp_path / "queue.json").write_text(json.dumps([run(1, "failed", "Not enough video memory"), run(2, "done"), queued]))
    zipped = zipfile.ZipFile(io.BytesIO(feedback.report(True, True)))
    assert zipped.read("run-r1-gs-1.log").strip() == b"FAILED: gs-1" and "run-r2-gs-2.log" in zipped.namelist()
    history = zipped.read("runs.log").decode()
    assert "fast-gs: failed  ERROR: Not enough video memory" in history and "50%, 9 s tile 2 of 2" in history
    assert "video_cards" in json.loads(zipped.read("machine.json"))
