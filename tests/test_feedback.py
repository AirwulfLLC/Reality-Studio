from __future__ import annotations

import email
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from aertak import config, crash, feedback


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
