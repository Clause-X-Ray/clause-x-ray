"""The desktop app's update check: is there a newer desktop release on GitHub?

Where this fits: ``clause_xray.desktop`` starts an :class:`UpdateChecker` in a background
thread when the window opens; the server (``app.server``, ``GET /api/update``) hands its
result to the page, and the header shows "Update verfügbar" only when there is a newer
release. The app never downloads or installs anything itself: the link opens the release
page in the user's browser, and the user installs the new (signed) version from there.

What leaves the computer: one HTTPS request to api.github.com per app start, without
cookies, tokens or anything about the user or their documents (GitHub sees the IP address
and the generic User-Agent below). Documented in docs/app.md ("Offline") and the
Datenschutzerklärung. The network guard (``netguard``) stays on: only this thread, only
for api.github.com, only for the length of the request (``NetworkGuard.allow``).
``--no-update-check`` switches it off.

Why the release *list* and not ``/releases/latest``: version tags also mark web-only
releases (v0.1.0 is the browser version, without a desktop build). Only a release that has
a Windows asset counts as a desktop update.

Failure is silent on purpose: offline, a proxy, GitHub's rate limit (60 requests an hour
per IP without a token) or an unexpected answer all mean "no update shown", logged at INFO
with the error type only.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from clause_xray.netguard import NetworkGuard

log = logging.getLogger(__name__)

REPO = "clause-x-ray/clause-x-ray"
API_HOST = "api.github.com"
RELEASES_API = f"https://{API_HOST}/repos/{REPO}/releases?per_page=30"
# The page the user is sent to. Built from the checked tag, never taken from the answer, so
# a changed or spoofed answer cannot point the "Update" link anywhere else.
RELEASE_PAGE = f"https://github.com/{REPO}/releases/tag/"
# Desktop release assets as built by scripts/build_desktop.py (zip and installer).
DESKTOP_ASSET = re.compile(r"^clause-x-ray-\d+\.\d+\.\d+-windows-x64(-setup\.exe|\.zip)$")
# Plain releases only: "v1.2.3" or "1.2.3". Pre-releases ("v1.3.0-rc1") are never offered.
VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
TIMEOUT_S = 10
MAX_BYTES = 2_000_000  # 30 releases are ~100 KB; anything far bigger is not GitHub's answer
# Generic on purpose: says which program asks, nothing about the user or the machine.
USER_AGENT = "clause-x-ray-desktop"

Fetch = Callable[[str], bytes]


def parse_version(tag: object) -> tuple[int, int, int] | None:
    """``"v1.2.3"`` -> ``(1, 2, 3)``; None for anything else (pre-releases included)."""
    m = VERSION.fullmatch(tag) if isinstance(tag, str) else None  # fullmatch: no trailing "\n"
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


@dataclass(frozen=True)
class Update:
    version: str  # "1.2.3", without the "v"
    url: str  # the release page on GitHub


def newest_desktop_update(releases: object, current: str) -> Update | None:
    """The newest published desktop release that is newer than ``current``, or None.

    ``releases``: the decoded answer of GitHub's "list releases" endpoint. Drafts,
    pre-releases, tags that are not plain versions and releases without a Windows asset
    are skipped. Raises ``ValueError`` if ``current`` is not a plain version.
    """
    now = parse_version(current)
    if now is None:
        raise ValueError(f"not a plain version: {current!r}")
    best: tuple[tuple[int, int, int], str] | None = None
    for rel in releases if isinstance(releases, list) else []:
        if not isinstance(rel, dict) or rel.get("draft") or rel.get("prerelease"):
            continue
        version = parse_version(rel.get("tag_name"))
        if version is None or version <= now:
            continue
        assets = rel.get("assets") if isinstance(rel.get("assets"), list) else []
        if not any(isinstance(a, dict) and DESKTOP_ASSET.fullmatch(str(a.get("name", ""))) for a in assets):
            continue
        if best is None or version > best[0]:
            best = (version, rel["tag_name"])
    if best is None:
        return None
    version, tag = best
    return Update(version=".".join(map(str, version)), url=RELEASE_PAGE + tag)


def github_fetch(guard: NetworkGuard | None) -> Fetch:
    """A fetch function for :class:`UpdateChecker` that goes through ``guard.allow``."""

    def fetch(url: str) -> bytes:
        # No proxy: urllib would otherwise read the system proxy settings, and the guard
        # only lets this thread reach api.github.com itself. Behind a mandatory proxy the
        # check fails (silently), which is acceptable for an optional hint.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": USER_AGENT,
            },
        )
        allow = guard.allow(API_HOST) if guard is not None else nullcontext()
        with allow, opener.open(req, timeout=TIMEOUT_S) as resp:
            body = resp.read(MAX_BYTES + 1)
        if len(body) > MAX_BYTES:
            raise ValueError("answer too large")
        return body

    return fetch


class UpdateChecker:
    """Runs the check once, in a background thread, and keeps the result for the page.

    :meth:`status` is what ``GET /api/update`` returns: ``{"status": "checking" | "current"
    | "available" | "failed", "current": "0.1.0", "latest": "0.2.0" | None, "url": ... |
    None}``. It waits up to ``wait_s`` for a running check, so the page needs one request.
    """

    def __init__(self, current: str, fetch: Fetch):
        self.current = current
        self._fetch = fetch
        self._done = threading.Event()
        self._status = "checking"
        self._update: Update | None = None

    def start(self) -> UpdateChecker:
        threading.Thread(target=self.run, name="update-check", daemon=True).start()
        return self

    def run(self) -> None:
        """The check itself; never raises."""
        start = time.perf_counter()
        try:
            releases = json.loads(self._fetch(RELEASES_API))
            self._update = newest_desktop_update(releases, self.current)
            self._status = "available" if self._update else "current"
            if self._update:
                log.info(
                    "Update check: version %s is available (this is %s) after %.1fs",
                    self._update.version, self.current, time.perf_counter() - start,
                )
            else:
                log.info("Update check: %s is the newest desktop release (%.1fs)", self.current,
                         time.perf_counter() - start)
        except Exception as e:  # noqa: BLE001 - an optional hint: any failure means "no update shown"
            self._status = "failed"
            log.info("Update check failed (%s): no update is shown", type(e).__name__)
        finally:
            self._done.set()

    def status(self, wait_s: float = 0.0) -> dict[str, Any]:
        self._done.wait(wait_s)
        u = self._update
        return {
            "status": self._status,
            "current": self.current,
            "latest": u.version if u else None,
            "url": u.url if u else None,
        }
