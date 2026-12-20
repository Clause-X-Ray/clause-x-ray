"""The FastAPI app: ``POST /api/classify``, ``GET /api/health`` and the built frontend at ``/``.

Where this fits: ``clause-xray serve`` (cli.py) loads the model and calls :func:`create_app`
with it; tests call :func:`create_app` with a fake classifier. The app factory takes the
classifier as an argument (instead of loading a global model on import) so that tests and
the server share all code except the model.

The API only reads the request and returns JSON. It makes no outgoing requests, and every
response carries a Content-Security-Policy that lets the browser load resources from this
server only, so the "nothing leaves this computer" promise is enforced, not just intended.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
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
    extract_text,
)
from clause_xray.app.classifier import Classifier
from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

# 'unsafe-inline' for styles only: Mantine sets CSS variables through inline style
# attributes and <style> tags. Scripts, fonts, images and requests: this origin only.
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
)


async def _limited(stream: AsyncGenerator[bytes, None], limit: int) -> AsyncGenerator[bytes, None]:
    """Pass the request body through, raising :class:`InputError` once it exceeds ``limit``.

    Checked while streaming, so an oversized upload is cut off early instead of being read
    into memory completely (the Content-Length header may be missing or wrong).
    """
    seen = 0
    async for chunk in stream:
        seen += len(chunk)
        if seen > limit:
            raise InputError(
                f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.", status_code=413
            )
        yield chunk


async def _read_upload(request: Request) -> tuple[str, bytes]:
    """File name and bytes of the ``file`` field of a multipart request, kept in memory.

    Why not ``request.form()``: Starlette spools uploads above 1 MB to a temporary file on
    disk, and uploaded AGB must never touch the disk. Raising the spool limit above the
    upload limit keeps every upload in memory.
    """
    parser = MultiPartParser(
        request.headers, _limited(request.stream(), MAX_UPLOAD_BYTES), max_files=1, max_fields=10
    )
    parser.spool_max_size = MAX_UPLOAD_BYTES + 1
    try:
        form = await parser.parse()
    except MultiPartException as e:
        raise InputError(f"The upload could not be read: {e.message}", status_code=400) from e
    try:
        upload = form.get("file")
        if not isinstance(upload, UploadFile):
            raise InputError("Send the document as a form field named 'file'.", status_code=400)
        return upload.filename or "", await upload.read()
    finally:
        await form.close()


def create_app(classifier: Classifier, static_dir: Path | None = FRONTEND_DIST) -> FastAPI:
    """Build the app around an already loaded ``classifier``.

    ``static_dir``: the built frontend (``frontend/dist``), served at ``/`` when it contains
    an ``index.html``; ``None`` or a missing build gives an API-only app.
    Raises ``ValueError`` if the topic tables do not match the classifier's labels.
    """
    topics.check_tables(classifier.labels)
    app = FastAPI(
        title="Clause X-ray",
        version=__version__,
        # No interactive docs: they load JavaScript and CSS from a CDN, which the local-only
        # rule forbids. The API is small and described in docs/app.md.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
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
            "limits": {"max_characters": MAX_TEXT_CHARS, "max_upload_bytes": MAX_UPLOAD_BYTES},
        }

    @app.post("/api/classify")
    async def classify(request: Request) -> dict[str, Any]:
        """Body: JSON ``{"text": "..."}`` or multipart with a ``file`` field (.txt / .pdf)."""
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            declared = request.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES + 64 * 1024:
                raise InputError(
                    f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                    status_code=413,
                )
            filename, data = await _read_upload(request)
            # pypdf is CPU work: off the event loop, like the model below.
            text = await run_in_threadpool(extract_text, filename, data)
            source = "pdf" if filename.lower().endswith(".pdf") else "txt"
        else:
            # Generous bound on the JSON body (UTF-8 umlauts take two bytes, escapes more)
            # before parsing; the exact limit is checked on the decoded text.
            body = await request.body()
            if len(body) > 6 * MAX_TEXT_CHARS:
                raise InputError(
                    f"The text is longer than {MAX_TEXT_CHARS:,} characters. "
                    "Upload one AGB at a time.",
                    status_code=413,
                )
            try:
                payload = await request.json()
            except ValueError as e:
                raise InputError(
                    'Send JSON {"text": "..."} or a file upload.', status_code=400
                ) from e
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str):
                raise InputError('Send JSON {"text": "..."} or a file upload.', status_code=400)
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
