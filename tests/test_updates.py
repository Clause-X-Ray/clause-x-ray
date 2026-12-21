"""Tests for the desktop app's update check (``clause_xray.updates``) and the network guard's
one exception for it (``NetworkGuard.allow``).

No request leaves the test: GitHub's answer is a fake ``fetch``, and the guard tests swap
the real ``getaddrinfo``/``connect`` for recorders before the guard is installed, so the
guard wraps fakes. TEST-NET addresses (192.0.2.0/24) are never routed anyway.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
from pathlib import Path

import pytest

from clause_xray import netguard, updates
from clause_xray.updates import UpdateChecker, newest_desktop_update, parse_version

WIN = "clause-x-ray-{v}-windows-x64-setup.exe"


def release(tag: str, *, assets: list[str] | None = None, draft=False, prerelease=False) -> dict:
    """One entry of GitHub's "list releases" answer, only the fields the check reads."""
    v = tag.lstrip("v")
    names = [WIN.format(v=v)] if assets is None else assets
    return {"tag_name": tag, "draft": draft, "prerelease": prerelease, "assets": [{"name": n} for n in names]}


@pytest.mark.parametrize(
    ("tag", "expected"),
    [("v1.2.3", (1, 2, 3)), ("0.10.0", (0, 10, 0)), ("v1.3.0-rc1", None), ("v1.2", None),
     ("latest", None), (None, None), (123, None)],
)
def test_parse_version(tag, expected):
    assert parse_version(tag) == expected


def test_newest_desktop_update_picks_the_highest_newer_desktop_release():
    releases = [
        release("v0.3.0", draft=True),  # not published
        release("v0.4.0-rc1"),  # pre-release tag
        release("v0.5.0", prerelease=True),  # marked pre-release
        release("v0.9.0", assets=[]),  # web-only release: no desktop build
        release("v0.9.1", assets=["clause-x-ray-0.9.1-linux.AppImage"]),  # no Windows asset
        release("v0.2.0", assets=["clause-x-ray-0.2.0-windows-x64.zip"]),  # zip counts too
        release("v0.10.0"),  # 0.10 > 0.9: compared as numbers, not text
        release("v0.1.0"),  # this version
        "garbage",
        {"tag_name": "v5.0.0"},  # no assets field
    ]
    u = newest_desktop_update(releases, "0.1.0")
    assert u == updates.Update("0.10.0", "https://github.com/clause-x-ray/clause-x-ray/releases/tag/v0.10.0")


def test_no_update_when_current_is_newest_or_answer_is_not_a_list():
    assert newest_desktop_update([release("v0.1.0"), release("v0.0.9")], "0.1.0") is None
    assert newest_desktop_update({"message": "API rate limit exceeded"}, "0.1.0") is None
    with pytest.raises(ValueError):
        newest_desktop_update([], "0.1.0.dev1")


def test_the_link_is_built_from_the_tag_not_taken_from_the_answer():
    rel = release("v1.0.0") | {"html_url": "https://evil.example/download"}
    u = newest_desktop_update([rel], "0.1.0")
    assert u is not None and u.url.startswith(updates.RELEASE_PAGE)


def test_checker_reports_available_current_and_failed(caplog):
    def answer(rels):
        return lambda url: json.dumps(rels).encode()

    caplog.set_level(logging.INFO, logger="clause_xray.updates")
    c = UpdateChecker("0.1.0", answer([release("v0.2.0")]))
    assert c.status()["status"] == "checking"
    c.run()
    assert c.status() == {
        "status": "available", "current": "0.1.0", "latest": "0.2.0",
        "url": "https://github.com/clause-x-ray/clause-x-ray/releases/tag/v0.2.0",
    }

    c = UpdateChecker("0.2.0", answer([release("v0.2.0")]))
    c.run()
    assert c.status()["status"] == "current" and c.status()["url"] is None

    def offline(url: str) -> bytes:
        raise OSError("secret detail that must not be logged")

    for fetch in (offline, lambda url: b"<html>not json</html>"):
        c = UpdateChecker("0.1.0", fetch)
        c.run()  # never raises
        assert c.status() == {"status": "failed", "current": "0.1.0", "latest": None, "url": None}
    assert "secret detail" not in caplog.text
    assert "Update check failed (OSError)" in caplog.text


def test_checker_start_runs_in_the_background_and_status_waits():
    gate = threading.Event()

    def slow(url: str) -> bytes:
        gate.wait(5)
        return json.dumps([release("v0.2.0")]).encode()

    c = UpdateChecker("0.1.0", slow).start()
    assert c.status()["status"] == "checking"  # no wait: answers at once
    gate.set()
    assert c.status(wait_s=5)["status"] == "available"


# ---------------------------------------------------------------------------------------
# The guard's exception for the update check
# ---------------------------------------------------------------------------------------

ADDR = "192.0.2.7"  # what the fake DNS answers for api.github.com


@pytest.fixture
def fake_net(monkeypatch):
    """Recorders instead of real DNS and connect; the guard installed afterwards wraps them."""
    connected: list[tuple] = []
    monkeypatch.setattr(
        socket, "getaddrinfo",
        lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ADDR, port))],
    )
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connected.append(addr))
    return connected


def try_reach(host: str, addr: str) -> list[str]:
    """Resolve ``host`` and connect to ``addr``; which of the two the guard blocked."""
    blocked = []
    try:
        socket.getaddrinfo(host, 443)
    except netguard.ExternalConnectionBlocked:
        blocked.append("dns")
    with socket.socket() as s:
        try:
            s.connect((addr, 443))
        except netguard.ExternalConnectionBlocked:
            blocked.append("connect")
    return blocked


def test_allow_opens_one_host_for_the_calling_thread_only(fake_net):
    with netguard.NetworkGuard() as guard:
        assert try_reach("api.github.com", ADDR) == ["dns", "connect"]  # closed by default
        with guard.allow("api.github.com"):
            assert try_reach("api.github.com", ADDR) == []
            assert try_reach("example.org", "192.0.2.8") == ["dns", "connect"]  # other hosts
            with socket.socket() as s, pytest.raises(netguard.ExternalConnectionBlocked):
                s.connect((ADDR, 80))  # HTTPS only
            other: list[list[str]] = []
            t = threading.Thread(target=lambda: other.append(try_reach("api.github.com", ADDR)))
            t.start()
            t.join()
            assert other == [["dns", "connect"]]  # other threads: still closed
        assert try_reach("api.github.com", ADDR) == ["dns", "connect"]  # closed again after
    assert fake_net == [(ADDR, 443)]  # the one connection that got through
    assert guard.allowed == [f"{ADDR}:443"]


def test_github_fetch_goes_through_the_guard_exception(fake_net, monkeypatch):
    """github_fetch opens the guard for api.github.com while it requests, without a proxy."""
    seen: dict = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def read(self, n):
            return b"[]"

    class FakeOpener:
        def open(self, req, timeout):
            socket.getaddrinfo(updates.API_HOST, 443)  # blocked unless allow() is active
            seen.update(url=req.full_url, ua=req.get_header("User-agent"), timeout=timeout)
            return FakeResponse()

    def build_opener(*handlers):
        seen["proxies"] = [h.proxies for h in handlers]
        return FakeOpener()

    monkeypatch.setattr(updates.urllib.request, "build_opener", build_opener)
    with netguard.NetworkGuard() as guard:
        assert updates.github_fetch(guard)(updates.RELEASES_API) == b"[]"
        with pytest.raises(netguard.ExternalConnectionBlocked):
            socket.getaddrinfo(updates.API_HOST, 443)  # closed again
    assert seen == {
        "proxies": [{}], "url": updates.RELEASES_API, "ua": "clause-x-ray-desktop", "timeout": updates.TIMEOUT_S,
    }


# ---------------------------------------------------------------------------------------
# Off unless asked for: settings.ini, the installer option, the zip default
# ---------------------------------------------------------------------------------------

PACKAGING = Path(__file__).parents[1] / "packaging" / "windows"


@pytest.mark.parametrize(
    ("content", "enabled"),
    [
        (None, False),  # no file (from source, or deleted)
        ("[updates]\ncheck=true\n", True),
        ("[updates]\ncheck = true\n", True),
        ("[updates]\r\ncheck=TRUE\r\n", True),  # as Windows' INI API may write it
        ("[updates]\ncheck=false\n", False),
        ("\ufeff[updates]\ncheck=true\n", True),  # Notepad's "UTF-8 with BOM"
        ("[updates]\n", False),  # key missing
        ("[updates]\ncheck=maybe\n", False),  # not a boolean
        ("no section at all\n", False),  # broken file
    ],
)
def test_update_check_reads_settings_ini_and_defaults_to_off(tmp_path, content, enabled):
    pytest.importorskip("fastapi")
    from clause_xray import desktop

    path = tmp_path / "settings.ini"
    if content is not None:
        path.write_bytes(content.encode())
    assert desktop.update_check_enabled(path) is enabled


def test_zip_default_settings_turn_the_check_off(tmp_path, monkeypatch):
    """The build writes settings.ini with the check off and ships PRIVACY.txt next to the exe."""
    pytest.importorskip("fastapi")
    import importlib.util

    from clause_xray import desktop

    spec = importlib.util.spec_from_file_location("build_desktop", PACKAGING.parents[1] / "scripts" / "build_desktop.py")
    build = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(build)
    except ImportError as e:  # build-only dependencies (group "build") missing
        pytest.skip(f"build script needs {e.name}")
    build.write_privacy_and_settings(tmp_path)
    import configparser

    cfg = configparser.ConfigParser()
    cfg.read(tmp_path / "settings.ini", encoding="ascii")  # parses, and is plain ASCII
    assert cfg.get("updates", "check") == "false"
    assert desktop.update_check_enabled(tmp_path / "settings.ini") is False
    assert (tmp_path / "PRIVACY.txt").read_bytes() == (PACKAGING / "PRIVACY.txt").read_bytes()


def test_installer_shows_the_privacy_text_and_offers_the_option():
    iss = (PACKAGING / "clause-x-ray.iss").read_text(encoding="utf-8")
    assert "InfoBeforeFile=PRIVACY.txt" in iss
    assert 'Name: "updatecheck"' in iss
    assert '"check"; String: "true"; Tasks: updatecheck' in iss
    assert '"check"; String: "false"; Tasks: not updatecheck' in iss
    privacy = (PACKAGING / "PRIVACY.txt").read_bytes()
    # Inno Setup reads a text file as UTF-8 only with a BOM; without it the umlauts break.
    assert privacy.startswith(b"\xef\xbb\xbf")
    text = privacy.decode("utf-8-sig")
    for must in ("api.github.com", "IP-Adresse", "settings.ini", "--no-update-check", "ZIP-Version"):
        assert must in text


def test_version_is_the_same_everywhere():
    """The release workflow names the release after pyproject.toml, the build names the files
    after clause_xray.__version__, the frontend shows package.json's: all must agree, and the
    update check needs a plain version."""
    import tomllib

    from clause_xray import __version__

    root = PACKAGING.parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    frontend = json.loads((root / "frontend" / "package.json").read_text(encoding="utf-8"))["version"]
    assert project == __version__ == frontend
    assert parse_version(__version__) is not None
