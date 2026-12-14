"""The update check: versions, the release it reads, and the daily cache."""
from aertak import update

RELEASE = {"tag_name": "v0.2.0", "html_url": "https://example.invalid/r",
           "assets": [{"name": "notes.txt", "browser_download_url": "x", "size": 1},
                      {"name": "Aertak-Reality-Studio-Setup-0.2.0.exe", "browser_download_url": "https://example.invalid/s",
                       "size": 123, "digest": "sha256:ABC"},
                      {"name": "Aertak-Reality-Studio-Update-0.2.0-r0123abcd45.exe",
                       "browser_download_url": "https://example.invalid/u", "size": 7, "digest": "sha256:DEF"}]}


def test_versions_compare_as_numbers():
    assert update.parse("v1.10.0") == (1, 10, 0)
    assert update.newer("1.10.0", "1.9.3")
    assert not update.newer("0.1.0", "0.1.0")
    assert not update.newer("0.1.0-beta", "0.1.0")


def test_release_finds_the_installer():
    found = update.release(RELEASE)
    assert found == {"version": "0.2.0", "page": "https://example.invalid/r", "installer": "https://example.invalid/s",
                     "size": 123, "sha256": "ABC",
                     "code": {"installer": "https://example.invalid/u", "size": 7, "sha256": "DEF",
                              "runtime": "0123abcd45"}}
    bare = update.release({"tag_name": "v0.2.0", "assets": []})
    assert bare["installer"] is None and bare["sha256"] is None and bare["page"] == update.PAGE


def test_check_asks_at_most_once_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    asked = []
    monkeypatch.setattr(update, "latest", lambda: asked.append(1) or update.release(RELEASE))
    monkeypatch.setattr(update, "__version__", "0.1.0")
    assert update.check()["version"] == "0.2.0"
    assert update.check()["version"] == "0.2.0"
    assert len(asked) == 1
    monkeypatch.setattr(update, "__version__", "0.2.0")
    assert update.check(force=True) is None and len(asked) == 2


def test_offline_is_quiet_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)

    def offline():
        raise OSError("no network")
    monkeypatch.setattr(update, "latest", offline)
    assert update.check() is None
    try:
        update.check(force=True, quiet=False)
    except OSError:
        pass
    else:
        raise AssertionError("expected the error")


def test_only_the_code_when_the_runtime_is_the_same(monkeypatch):
    found = update.release(RELEASE)
    monkeypatch.setattr(update, "runtime_id", lambda: "0123abcd45")
    small = update.pick(found)
    assert small["small"] and small["installer"] == "https://example.invalid/u" and small["sha256"] == "DEF"
    for other in ("ffffffffff", None):
        monkeypatch.setattr(update, "runtime_id", lambda other=other: other)
        full = update.pick(found)
        assert not full["small"] and full["installer"] == "https://example.invalid/s" and full["size"] == 123


def test_the_preference_turns_the_check_off(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    monkeypatch.delenv("AERTAK_NO_UPDATE_CHECK", raising=False)
    assert update.enabled()
    update.config.change(update_check=False)
    assert not update.enabled()


def test_a_version_is_offered_at_most_once_a_day(tmp_path, monkeypatch):
    monkeypatch.setattr(update.config, "HOME", tmp_path)
    assert not update.offer(None)
    assert update.offer({"version": "0.2.0"})
    assert not update.offer({"version": "0.2.0"})
    assert update.offer({"version": "0.3.0"})
    update.config.write_json(tmp_path / "asked.json", {"version": "0.3.0", "at": 0})
    assert update.offer({"version": "0.3.0"})
