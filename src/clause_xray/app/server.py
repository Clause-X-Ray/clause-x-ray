"""The FastAPI app: ``POST /api/classify``, ``GET /api/health`` and the built frontend at ``/``.

Where this fits: ``clause-xray serve`` (cli.py) loads the model and calls :func:`create_app`
with it; tests call :func:`create_app` with a fake classifier. The app factory takes the
classifier as an argument (instead of loading a global model on import) so that tests and
the server share all code except the model.

The API only reads the request and returns JSON. It makes no outgoing requests, and every
response carries a Content-Security-Policy that lets the browser load resources from this
server only, so the "nothing leaves this computer" promise is enforced, not just intended.
The one exception lives outside this module: the desktop app's update check
(``clause_xray.updates``) asks GitHub for the newest release; this app only passes its
result on through ``GET /api/update``, which exists in the desktop app only.
"""

from __future__ import annotations

import json
import logging
import os
import traceback
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from clause_xray import __version__
from clause_xray.app import topics
from clause_xray.app.analyse import (
    MAX_TEXT_CHARS,
    MAX_UPLOAD_BYTES,
    InputError,
    analyse,
    check_text,
    de_int,
    extract_text,
)
from clause_xray.app.classifier import Classifier
from clause_xray.data import REPO_ROOT
from clause_xray.updates import UpdateChecker

log = logging.getLogger(__name__)

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

# Where this app runs, which decides the privacy statement the UI shows:
# - "local": on the user's own computer (Docker, `clause-xray serve`, later the desktop app);
#   the document never leaves that computer.
# - "hosted": a public web version on a server (docs/app-plan.md step 5a); the document is
#   sent to that server, so the UI must not promise "stays on this computer".
# The frontend reads it from /api/health and keeps the wording in one module
# (frontend/src/privacy.ts). Default "local": that is how the app is run today.
DEPLOYMENT_ENV = "CLAUSE_XRAY_DEPLOYMENT"
DEPLOYMENTS = ("local", "hosted")


def resolve_deployment(value: str | None = None) -> str:
    """The deployment mode from ``value``, else ``CLAUSE_XRAY_DEPLOYMENT``, else "local".

    Raises ``ValueError`` for anything else: a typo ("hostd") must stop the start, not fall
    back to "local" and show the wrong privacy promise on a public server.
    """
    raw = value if value is not None else os.environ.get(DEPLOYMENT_ENV, "")
    mode = raw.strip().lower() or "local"
    if mode not in DEPLOYMENTS:
        raise ValueError(
            f"{DEPLOYMENT_ENV}={raw!r} is not a deployment mode; use one of: "
            + ", ".join(DEPLOYMENTS)
        )
    return mode

# 'unsafe-inline' for styles only: Mantine sets CSS variables through inline style
# attributes and <style> tags. Scripts, fonts, images and requests: this origin only.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
# Which pages may show the app in a frame when it runs "hosted". A Hugging Face Space page
# (huggingface.co/spaces/...) shows the app inside an iframe from *.hf.space, so with
# frame-ancestors 'none' the Space page would stay blank. Only huggingface.co is allowed:
# any other site framing the hosted app could overlay it (clickjacking). Locally nothing may
# frame the app, as before.
HOSTED_FRAME_ANCESTORS = "'self' https://huggingface.co"


def security_headers_for(deployment: str) -> dict[str, str]:
    """The security headers for ``deployment``: the same everywhere except frame-ancestors."""
    if deployment != "hosted":
        return dict(SECURITY_HEADERS)
    csp = CSP.replace("frame-ancestors 'none'", f"frame-ancestors {HOSTED_FRAME_ANCESTORS}")
    return {**SECURITY_HEADERS, "Content-Security-Policy": csp}
# Generous bound on a JSON body: UTF-8 umlauts take two bytes and JSON escapes up to six
# ("\u00e4"), so 6 bytes per character always fits MAX_TEXT_CHARS of text. The exact limit
# is checked on the decoded text.
MAX_JSON_BYTES = 6 * MAX_TEXT_CHARS
# Allowance for what a multipart body carries besides the file: boundaries, part headers
# (with the file name) and maybe a few small fields. Used by the Content-Length pre-check and
# the streaming check alike, so a file of exactly MAX_UPLOAD_BYTES (the limit the drop zone
# shows) is accepted. The file's own size is checked separately after parsing, so this
# slack cannot be used to send a bigger file.
MULTIPART_OVERHEAD_BYTES = 64 * 1024
# Messages for the user are German, like the UI (see analyse.InputError).
TOO_LONG_TEXT = (
    f"Der Text ist länger als {de_int(MAX_TEXT_CHARS)} Zeichen. "
    "Laden Sie bitte nur eine AGB auf einmal hoch."
)
WRONG_BODY = 'Senden Sie JSON {"text": "..."} oder laden Sie eine Datei hoch.'


def _too_large_file() -> InputError:
    return InputError(
        f"Die Datei ist größer als {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", status_code=413
    )


async def _limited(
    stream: AsyncGenerator[bytes, None], limit: int, error: InputError
) -> AsyncGenerator[bytes, None]:
    """Pass the request body through, raising ``error`` once it exceeds ``limit`` bytes.

    Checked while streaming, so an oversized body is cut off early instead of being read
    into memory completely (the Content-Length header may be missing or wrong).
    """
    seen = 0
    async for chunk in stream:
        seen += len(chunk)
        if seen > limit:
            raise error
        yield chunk


def _declared_length(request: Request) -> int | None:
    declared = request.headers.get("content-length", "")
    return int(declared) if declared.isdigit() else None


async def _read_json_text(request: Request) -> str:
    """The ``text`` field of a JSON body, read with the size limit applied while streaming."""
    declared = _declared_length(request)
    if declared is not None and declared > MAX_JSON_BYTES:
        raise InputError(TOO_LONG_TEXT, status_code=413)
    error = InputError(TOO_LONG_TEXT, status_code=413)
    body = b"".join([c async for c in _limited(request.stream(), MAX_JSON_BYTES, error)])
    try:
        payload = json.loads(body)
    except ValueError as e:  # also UnicodeDecodeError
        raise InputError(WRONG_BODY, status_code=400) from e
    text = payload.get("text") if isinstance(payload, dict) else None
    if not isinstance(text, str):
        raise InputError(WRONG_BODY, status_code=400)
    return text


async def _read_upload(request: Request) -> tuple[str, bytes]:
    """File name and bytes of the ``file`` field of a multipart request, kept in memory.

    Why not ``request.form()``: Starlette spools uploads above 1 MB to a temporary file on
    disk, and uploaded AGB must never touch the disk. Raising the spool limit above the
    upload limit keeps every upload in memory.
    """
    parser = MultiPartParser(
        request.headers,
        _limited(request.stream(), MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES, _too_large_file()),
        max_files=1,
        max_fields=10,
    )
    parser.spool_max_size = MAX_UPLOAD_BYTES + 1
    try:
        form = await parser.parse()
    except MultiPartException as e:
        # Starlette's message is English and technical ("Too many files"): log it, show a
        # German one. It names limits, never content of the upload.
        log.info("Multipart upload rejected: %s", e.message)
        raise InputError(
            "Der Upload konnte nicht gelesen werden. Laden Sie bitte genau eine Datei hoch.",
            status_code=400,
        ) from e
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise InputError(
                "Senden Sie das Dokument als Formularfeld mit dem Namen 'file'.", status_code=400
            )
        data = await upload.read()
        # The body limit above includes the multipart overhead; the file itself gets the
        # exact limit.
        if len(data) > MAX_UPLOAD_BYTES:
            raise _too_large_file()
        return upload.filename or "", data
    finally:
        await form.close()


def create_app(
    classifier: Classifier,
    static_dir: Path | None = FRONTEND_DIST,
    deployment: str | None = None,
    desktop: bool = False,
    updates: UpdateChecker | None = None,
) -> FastAPI:
    """Build the app around an already loaded ``classifier``.

    ``static_dir``: the built frontend (``frontend/dist``), served at ``/`` when it contains
    an ``index.html``; ``None`` or a missing build gives an API-only app.
    ``deployment``: "local" or "hosted" (see :func:`resolve_deployment`; None reads the
    environment). Raises ``ValueError`` for an unknown deployment mode, or if the topic
    tables do not match the classifier's labels.
    ``desktop``: True in the desktop app; the page then hides "App herunterladen" (the user
    already has the app). ``updates``: the desktop app's update check; with it,
    ``GET /api/update`` reports its result, without it that route does not exist.
    """
    deployment = resolve_deployment(deployment)
    headers = security_headers_for(deployment)
    topics.check_tables(classifier.labels)
    app = FastAPI(
        title="Clause X-ray",
        version=__version__,
        # No interactive docs: they load JavaScript and CSS from a CDN, which the local-only
        # rule forbids. The API is small and described in docs/app.md.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        # FastAPI's native OpenTelemetry support stays off even if a tracer/meter/logger
        # provider gets configured in the environment: spans and logs could carry request
        # details, and the app sends nothing anywhere.
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next) -> Response:
        """Add the security headers to every response, also to errors.

        This middleware is also the catch-all error handler. Why here and not with
        ``@app.exception_handler(Exception)``: Starlette runs that handler outside all user
        middleware, so its response would miss the CSP, and it re-raises the exception
        afterwards, so uvicorn logs the full traceback. An exception message can quote the
        document (a KeyError with a word from it, a model error with the input), so neither
        the message nor the traceback is logged: only the type and where it was raised.
        """
        try:
            response = await call_next(request)
        except Exception as e:  # noqa: BLE001 - deliberate catch-all, see docstring
            frames = traceback.extract_tb(e.__traceback__)
            where = f"{Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else "?"
            log.error(
                "Unhandled %s at %s while handling %s %s",
                type(e).__name__, where, request.method, request.url.path,
            )
            response = JSONResponse(
                {
                    "detail": "Auf dem Server ist ein Fehler aufgetreten. "
                    "Das Dokument wurde nicht durchleuchtet."
                },
                status_code=500,
            )
        response.headers.update(headers)
        if request.url.path.startswith("/api/"):
            # API answers contain the document's clauses: no browser or WebView cache may
            # keep them on disk.
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(InputError)
    async def input_error(request: Request, exc: InputError) -> JSONResponse:
        # The message is ours (never echoes the input), so it is safe to log and return.
        log.info("Rejected input: %s", exc.message)
        return JSONResponse({"detail": exc.message}, status_code=exc.status_code)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": classifier.name,
            "loaded": True,
            "device": classifier.device,
            "version": __version__,
            "deployment": deployment,
            "desktop": desktop,
            # Desktop app only: whether it asks GitHub for updates (the privacy page says so).
            "update_check": updates is not None,
            "limits": {"max_characters": MAX_TEXT_CHARS, "max_upload_bytes": MAX_UPLOAD_BYTES},
        }

    if updates is not None:

        @app.get("/api/update")
        def update() -> dict[str, Any]:
            """The update check's result. Waits up to 15 s for a check still running, so the
            page asks once; a sync route, so the wait blocks a worker thread, not the loop."""
            return updates.status(wait_s=15.0)

    @app.post("/api/classify")
    async def classify(request: Request) -> dict[str, Any]:
        """Body: JSON ``{"text": "..."}`` or multipart with a ``file`` field (.txt / .pdf)."""
        # Media types are case-insensitive (RFC 9110): "Multipart/Form-Data" is a file upload.
        content_type = request.headers.get("content-type", "").lower()
        if content_type.startswith("multipart/form-data"):
            # Slack for the multipart boundaries and part headers around the file.
            declared = _declared_length(request)
            if declared is not None and declared > MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES:
                raise _too_large_file()
            filename, data = await _read_upload(request)
            # pypdf is CPU work: off the event loop, like the model below.
            text = await run_in_threadpool(extract_text, filename, data)
            source = "pdf" if filename.lower().endswith(".pdf") else "txt"
        else:
            text = await _read_json_text(request)
            source = "text"
        check_text(text)
        log.info("Classify request: %s input, %d characters", source, len(text))
        # Tokenizing and the model forward pass block for seconds: run them in a worker
        # thread so the server still answers /api/health meanwhile.
        return await run_in_threadpool(analyse, text, classifier)

    if static_dir is not None and (Path(static_dir) / "index.html").is_file():
        # Mounted last, so /api/* routes take precedence. html=True serves index.html at /.
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="frontend")
    return app
