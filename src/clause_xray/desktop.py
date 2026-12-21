"""The desktop app: the local server and the UI in a native window, offline but for one update check.

Where this fits: step 4 of docs/app-plan.md. ``scripts/build_desktop.py`` packages this
module with PyInstaller (entry script ``packaging/windows/desktop_entry.py``) into a folder
with ``Clause X-ray.exe``, the int8 ONNX model and the built frontend. For development it
also runs from the repo:

    uv run --group app --group desktop clause-xray desktop --model-dir models/gbert-base-seed43-onnx

How it works:

1. A network guard (``clause_xray.netguard``) is installed first, before any library is
   imported that could open a connection: only loopback connections are allowed.
2. A window opens at once with a short loading message (pywebview, drawn by Microsoft Edge
   WebView2, which ships with Windows 10/11).
3. In a background thread the ONNX model loads (``OnnxClassifier``, no PyTorch), the FastAPI
   app from ``clause_xray.app.server`` starts with uvicorn on 127.0.0.1 and a random free
   port, in this process, and the window switches to it.
4. Closing the window stops the server; the process exits.

The update check (``clause_xray.updates``) starts with step 3 in its own thread: one request
to api.github.com, let through the guard for that thread and host only. The header shows
"Update auf vX" if GitHub has a newer desktop release; otherwise nothing changes. Documents
are never part of it. It runs only if the user asked for it: ``settings.ini`` next to the
exe says ``check=true`` (the installer writes it from its "Automatisch nach Updates
suchen" option; the zip ships ``check=false``). A missing or unreadable file means off.
``--no-update-check`` / ``--update-check`` override the file; ``--self-test`` never runs it
(it must stay at "external connection attempts: 0").

The deployment mode is always "local" (the document never leaves this computer), whatever
the environment says. If WebView2 is missing, the app opens the same local page in the
default browser instead and shows a small dialog; closing that dialog stops the server.

Privacy in the wrapper (the server already never stores or logs uploaded text): the log
goes to the user's app-data folder and carries counts, timings and error types only;
uncaught errors are logged with their type and location, never their message (a message can
quote the document); the WebView runs in private mode, so nothing of a session is kept.

``--self-test`` starts the server without a window, classifies a built-in sample through
real HTTP with the network guard on, and exits with 0 only if that worked and no external
connection was attempted. Used by the build script and the release smoke test.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from clause_xray.netguard import NetworkGuard
from clause_xray.updates import UpdateChecker, github_fetch

# Timer for "ready after X s": starts when this module is imported, i.e. right after the
# interpreter (and, in the packaged app, the bootloader) started.
T0 = time.perf_counter()

APP_NAME = "Clause X-ray"
SETTINGS_NAME = "settings.ini"
log = logging.getLogger("clause_xray.desktop")
# The guard of the running app (set by main); tests uninstall it afterwards.
GUARD: NetworkGuard | None = None

# Set before anything that reads them is imported. The ONNX path does not import
# transformers or huggingface_hub at all; these are a second line of defence in case a
# future change does.
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    # Chromium switches for the WebView2 browser process: no background networking
    # (component updates, field trials, safe-browsing list downloads, pings). The page
    # itself can only reach this app's server (CSP). Windows keeps the runtime updated
    # through its own update service, outside the app.
    "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS": (
        "--disable-background-networking --disable-component-update --disable-sync "
        "--disable-domain-reliability --no-pings"
    ),
}

# A German sample shop AGB for --self-test (the app only knows German AGB).
SELF_TEST_TEXT = """\
1. Geltungsbereich
Diese Allgemeinen Geschäftsbedingungen gelten für alle Bestellungen über unseren Onlineshop.

2. Zahlung
Die Zahlung erfolgt per Rechnung, Lastschrift oder PayPal.

3. Widerrufsrecht
Sie haben das Recht, binnen vierzehn Tagen ohne Angabe von Gründen diesen Vertrag zu widerrufen.

4. Lieferung
Die Lieferung erfolgt innerhalb von drei bis fünf Werktagen nach Zahlungseingang.
"""

LOADING_HTML = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<style>body{font-family:system-ui,sans-serif;display:flex;align-items:center;justify-content:center;
height:100vh;margin:0;color:#334155;background:#f8fafc}@media(prefers-color-scheme:dark){body{
color:#cbd5e1;background:#0f172a}}</style></head><body><p>Clause X-ray wird gestartet …</p></body></html>"""

ERROR_HTML = """<!doctype html><html lang="de"><head><meta charset="utf-8">
<style>body{{font-family:system-ui,sans-serif;max-width:40rem;margin:4rem auto;padding:0 1rem;
color:#334155;background:#f8fafc}}code{{font-size:.9em}}</style></head><body>
<h1>Clause X-ray konnte nicht starten</h1><p>{message}</p>
<p>Ein Protokoll (ohne Dokumentinhalte) liegt in:<br><code>{log_dir}</code></p></body></html>"""


# ---------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------


def is_frozen() -> bool:
    """True in the PyInstaller build."""
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Where the packaged app keeps its data files (``_internal`` next to the exe)."""
    return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))


def app_data_dir() -> Path:
    """The user's folder for this app: ``%LOCALAPPDATA%\\Clause X-ray`` on Windows.

    Local (not roaming) app data: logs and the WebView profile belong to this machine.
    """
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / APP_NAME if base else Path.home() / ".clause-x-ray"
    root.mkdir(parents=True, exist_ok=True)
    return root


def settings_file() -> Path:
    """``settings.ini`` next to ``Clause X-ray.exe`` (from source: next to the Python exe,
    where there is none, so the check stays off unless ``--update-check`` is given)."""
    return Path(sys.executable).parent / SETTINGS_NAME


def update_check_enabled(path: Path) -> bool:
    """``[updates] check`` from ``path``; False if the file or the key is missing or broken.

    Off unless asked for: SignPath Foundation's terms (and the privacy promise) allow a
    request to a host the user did not choose only when the user turned it on.
    """
    import configparser

    cfg = configparser.ConfigParser()
    try:
        cfg.read(path, encoding="utf-8-sig")  # -sig: Notepad's "UTF-8 with BOM" too
        return cfg.getboolean("updates", "check", fallback=False)
    except (configparser.Error, ValueError, OSError, UnicodeDecodeError):
        log.warning("%s is unreadable: update check off", path)
        return False


def default_model_dir() -> Path | None:
    """The bundled model in the packaged app; None when running from source."""
    return bundle_dir() / "model" if is_frozen() else None


def default_frontend_dir() -> Path:
    if is_frozen():
        return bundle_dir() / "frontend"
    from clause_xray.app.server import FRONTEND_DIST

    return FRONTEND_DIST


# ---------------------------------------------------------------------------------------
# Logging and uncaught errors
# ---------------------------------------------------------------------------------------


def _safe_excepthook(exc_type, exc, tb) -> None:
    """Log an uncaught error by type and place only: its message could quote the document."""
    frames = traceback.extract_tb(tb)
    where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "?"
    log.error("Uncaught %s at %s", exc_type.__name__, where)


def install_safe_excepthooks() -> None:
    sys.excepthook = _safe_excepthook
    threading.excepthook = lambda a: _safe_excepthook(a.exc_type, a.exc_value, a.exc_traceback)


def setup_desktop_logging(verbosity: int = 0) -> Path:
    from clause_xray.log import setup_logging

    log_dir = app_data_dir() / "logs"
    setup_logging(verbosity, command="desktop", log_file=True, log_dir=log_dir, keep=10)
    # uvicorn's own messages (startup, errors) into the same log; no access log.
    ours = logging.getLogger("clause_xray")
    uv_log = logging.getLogger("uvicorn")
    uv_log.handlers = list(ours.handlers)
    uv_log.setLevel(logging.INFO)
    uv_log.propagate = False
    return log_dir


# ---------------------------------------------------------------------------------------
# The local server
# ---------------------------------------------------------------------------------------


class LocalServer:
    """uvicorn in a background thread on 127.0.0.1 and a free port chosen by the OS.

    The socket is bound here and handed to uvicorn, so no other program can take the port
    between choosing and using it. Random rather than fixed (8000): a second app or an old
    instance on that port cannot block the start.
    """

    def __init__(self, app, host: str = "127.0.0.1"):
        import socket

        import uvicorn

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind((host, 0))
        self.port = self._sock.getsockname()[1]
        self.url = f"http://{host}:{self.port}/"
        config = uvicorn.Config(
            app,
            log_config=None,
            access_log=False,
            # Fixed implementations instead of "auto": no optional C extensions are probed,
            # and the packaged app contains exactly what is used.
            http="h11",
            ws="none",
            loop="asyncio",
            lifespan="off",
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run, kwargs={"sockets": [self._sock]}, name="uvicorn", daemon=True
        )

    def start(self, timeout: float = 30.0) -> LocalServer:
        self._thread.start()
        deadline = time.monotonic() + timeout
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("The local server did not start")
            time.sleep(0.02)
        log.info("Local server on %s", self.url)
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._server.should_exit = True
        self._thread.join(timeout)
        self._sock.close()
        log.info("Local server stopped")


def build_app(model_dir: Path, frontend_dir: Path | None, updates: UpdateChecker | None = None):
    """Load the ONNX model and build the FastAPI app (deployment "local", desktop)."""
    from clause_xray.app import classifier as app_classifier
    from clause_xray.app import server
    from clause_xray.log import step

    model_dir = app_classifier.resolve_model_dir(model_dir, backend="onnx")
    with step(f"Load model from {model_dir}"):
        clf = app_classifier.load_classifier(model_dir, backend="onnx")
    log.info("Model %s, %d topics", clf.name, len(clf.labels))
    if frontend_dir is None or not (Path(frontend_dir) / "index.html").is_file():
        log.warning("No built frontend in %s: API only", frontend_dir)
    return server.create_app(clf, static_dir=frontend_dir, deployment="local", desktop=True, updates=updates)


def _no_proxy_opener():
    """An HTTP client that never uses a proxy: on Windows urllib would otherwise read the
    system proxy settings and send even a 127.0.0.1 request to a proxy on another host."""
    import urllib.request

    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def self_test(server: LocalServer, guard: NetworkGuard) -> bool:
    """Classify :data:`SELF_TEST_TEXT` through the running server; True if all went well."""
    import json
    import urllib.request

    opener = _no_proxy_opener()
    health = json.loads(opener.open(server.url + "api/health", timeout=30).read())
    req = urllib.request.Request(
        server.url + "api/classify",
        data=json.dumps({"text": SELF_TEST_TEXT}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    result = json.loads(opener.open(req, timeout=120).read())
    took = time.perf_counter() - start
    index = opener.open(server.url, timeout=30).read()
    ok = (
        health.get("deployment") == "local"
        and len(result.get("clauses", [])) >= 3
        and b"<div id=\"root\"" in index
        and not guard.blocked
    )
    log.info(
        "Self-test %s: %d clauses classified in %.2fs, frontend served: %s, "
        "external connection attempts: %d, version %s, model %s",
        "passed" if ok else "FAILED",
        len(result.get("clauses", [])),
        took,
        b"<div id=\"root\"" in index,
        len(guard.blocked),
        health.get("version"),
        health.get("model"),
    )
    return ok


# ---------------------------------------------------------------------------------------
# WebView2 and the window
# ---------------------------------------------------------------------------------------

# The WebView2 runtime registers itself under this client id (Microsoft's documented way to
# detect it, "Detect if a WebView2 Runtime is already installed").
WEBVIEW2_CLIENT = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


def webview2_version() -> str | None:
    """The installed WebView2 runtime version, or None (also on non-Windows systems)."""
    if sys.platform != "win32":
        return None
    import winreg

    keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\\" + WEBVIEW2_CLIENT),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\\" + WEBVIEW2_CLIENT),
        (winreg.HKEY_CURRENT_USER, r"Software\\" + WEBVIEW2_CLIENT),
    ]
    for hive, key in keys:
        try:
            with winreg.OpenKey(hive, key) as k:
                version, _ = winreg.QueryValueEx(k, "pv")
        except OSError:
            continue
        if version and version != "0.0.0.0":
            return str(version)
    return None


def _message_box(text: str, title: str = APP_NAME) -> None:
    """A plain Windows message box (blocks until closed); logged elsewhere."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)  # MB_ICONINFORMATION
    else:
        log.warning("%s", text)


def run_in_browser(app, log_dir: Path) -> int:
    """Fallback without WebView2: serve, open the default browser, stop when the dialog closes."""
    import webbrowser

    server = LocalServer(app).start()
    webbrowser.open(server.url)
    _message_box(
        "Clause X-ray läuft in Ihrem Browser, weil die Microsoft Edge WebView2 Runtime auf "
        "diesem Computer fehlt.\n\nDie Seite ist nur auf diesem Computer erreichbar "
        f"({server.url}).\n\nZum Beenden dieses Fenster schließen (OK).\n\n"
        "Für die App im eigenen Fenster: die WebView2 Runtime von Microsoft installieren."
    )
    server.stop()
    return 0


def run_window(model_dir: Path, frontend_dir: Path, log_dir: Path, updates: UpdateChecker | None = None) -> int:
    import webview

    from clause_xray import __version__

    # Downloads (the result export) are saved where the user chooses, like in a browser.
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        f"{APP_NAME} {__version__}",
        html=LOADING_HTML,
        width=1280,
        height=860,
        min_size=(900, 600),
        text_select=True,
        zoomable=True,
    )
    window.events.shown += lambda: log.info("Window shown after %.1fs", time.perf_counter() - T0)
    state: dict = {}

    def start_backend() -> None:
        # Runs while pywebview sets up the window and WebView2 (seconds on a cold start):
        # importing FastAPI and onnxruntime and loading the model overlap with that instead
        # of following it.
        try:
            state["server"] = LocalServer(build_app(model_dir, frontend_dir, updates)).start()
        except Exception as e:  # noqa: BLE001 - reported in the window by boot()
            state["error"] = e

    backend = threading.Thread(target=start_backend, name="backend", daemon=True)
    backend.start()

    def boot() -> None:
        backend.join()
        if "server" in state:
            window.load_url(state["server"].url)
            log.info("Ready after %.1fs (window shows the app)", time.perf_counter() - T0)
            return
        e = state["error"]
        _safe_excepthook(type(e), e, e.__traceback__)
        message = str(e) if isinstance(e, FileNotFoundError) else "Ein interner Fehler ist aufgetreten."
        import html

        window.load_html(ERROR_HTML.format(message=html.escape(message), log_dir=html.escape(str(log_dir))))

    # private_mode (pywebview's default, set explicitly): no cookies, cache or local storage
    # survive the session. storage_path keeps WebView2's profile folder in our app data
    # instead of next to the exe (which may be read-only in Program Files).
    webview.start(
        boot,
        gui="edgechromium" if sys.platform == "win32" else None,
        private_mode=True,
        storage_path=str(app_data_dir() / "webview"),
    )
    if "server" in state:
        state["server"].stop()
    return 0


# ---------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clause-x-ray", description=f"{APP_NAME}, desktop app")
    p.add_argument("--model-dir", type=Path, default=None, help="folder from `clause-xray export-onnx`")
    p.add_argument("--frontend-dir", type=Path, default=None, help="built frontend (frontend/dist)")
    p.add_argument("--self-test", action="store_true", help="classify a sample without a window, then exit")
    p.add_argument("--browser", action="store_true", help="open in the default browser instead of a window")
    checks = p.add_mutually_exclusive_group()
    checks.add_argument(
        "--no-update-check", action="store_true", help="do not ask GitHub for a newer version (fully offline)"
    )
    checks.add_argument(
        "--update-check", action="store_true", help="ask GitHub for a newer version even if settings.ini says no"
    )
    p.add_argument("-v", "--verbose", action="store_true", help="DEBUG details in the log")
    args = p.parse_args(argv)

    global GUARD
    guard = GUARD = NetworkGuard().install()
    os.environ.update(OFFLINE_ENV)
    os.environ["CLAUSE_XRAY_DEPLOYMENT"] = "local"
    log_dir = setup_desktop_logging(1 if args.verbose else 0)
    install_safe_excepthooks()

    from clause_xray import __version__

    log.info("%s %s starting (%s)", APP_NAME, __version__, "packaged" if is_frozen() else "from source")
    model_dir = args.model_dir or default_model_dir()
    if model_dir is None:
        log.error("Pass --model-dir with the folder from `clause-xray export-onnx`")
        return 2
    frontend_dir = args.frontend_dir or default_frontend_dir()

    if args.self_test:
        server = LocalServer(build_app(model_dir, frontend_dir)).start()
        try:
            ok = self_test(server, guard)
        finally:
            server.stop()
        log.info("Total self-test time %.1fs", time.perf_counter() - T0)
        return 0 if ok else 1

    # Started before the model loads, so the answer is usually there when the page asks.
    updates = None
    if args.no_update_check:
        log.info("Update check off (--no-update-check)")
    elif args.update_check or update_check_enabled(settings_file()):
        updates = UpdateChecker(__version__, github_fetch(guard)).start()
    else:
        log.info("Update check off (%s)", SETTINGS_NAME)

    if args.browser:
        return run_in_browser(build_app(model_dir, frontend_dir, updates), log_dir)
    version = webview2_version()
    if sys.platform == "win32" and version is None:
        log.warning("Microsoft Edge WebView2 Runtime not found: opening the default browser instead")
        return run_in_browser(build_app(model_dir, frontend_dir, updates), log_dir)
    log.info("WebView2 runtime %s", version)
    return run_window(model_dir, frontend_dir, log_dir, updates)


if __name__ == "__main__":
    sys.exit(main())
