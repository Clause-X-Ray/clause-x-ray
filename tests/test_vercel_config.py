"""The Vercel config of the browser version (vercel.json, docs/deploy-vercel.md).

The privacy promise of the browser build ("the document stays in the browser") is enforced
by the Content-Security-Policy: the page may connect only to itself and to the Hugging Face
hosts the model download goes through. These tests keep it that way: no analytics, no CDN,
no wildcard, and the build really is the browser build.
"""

from __future__ import annotations

import json
import re

from clause_xray.data import REPO_ROOT

CONFIG = json.loads((REPO_ROOT / "vercel.json").read_text(encoding="utf-8"))
HF_HOSTS = {
    "https://huggingface.co",
    "https://cdn-lfs.huggingface.co",
    "https://cdn-lfs.hf.co",
    "https://cdn-lfs-us-1.hf.co",
    "https://cdn-lfs-eu-1.hf.co",
    "https://cas-bridge.xethub.hf.co",
}


def _headers(source: str = "/(.*)") -> dict[str, str]:
    block = next(h for h in CONFIG["headers"] if h["source"] == source)
    return {h["key"]: h["value"] for h in block["headers"]}


def _csp() -> dict[str, list[str]]:
    parts = [p.strip().split() for p in _headers()["Content-Security-Policy"].split(";") if p.strip()]
    return {p[0]: p[1:] for p in parts}


def test_build_is_the_browser_build_and_git_deploys_are_off():
    assert "VITE_CLAUSE_XRAY_DEPLOYMENT=browser" in CONFIG["buildCommand"]
    assert CONFIG["outputDirectory"] == "frontend/dist"
    # Deploys come from the CI workflow after the checks, never from Vercel's git hook.
    assert CONFIG["git"]["deploymentEnabled"] is False


def test_csp_allows_only_this_site_and_the_model_download():
    csp = _csp()
    assert csp["default-src"] == ["'self'"]
    assert set(csp["connect-src"]) == {"'self'"} | HF_HOSTS
    # wasm needs 'wasm-unsafe-eval'; no 'unsafe-eval', no inline scripts, no other origin.
    assert csp["script-src"] == ["'self'", "'wasm-unsafe-eval'"]
    assert csp["worker-src"] == ["'self'"]
    assert csp["frame-ancestors"] == ["'none'"] and csp["object-src"] == ["'none'"]
    assert not any("*" in v for values in csp.values() for v in values)


def test_no_analytics_or_tracking():
    text = json.dumps(CONFIG).lower()
    for word in ("analytics", "insights", "speed-insights", "googletagmanager", "plausible", "va.vercel"):
        assert word not in text


def test_model_url_host_is_allowed_by_the_csp():
    config_ts = (REPO_ROOT / "frontend" / "src" / "browser" / "config.ts").read_text(encoding="utf-8")
    hosts = set(re.findall(r'"(https://[^"/]+)"', config_ts))
    assert hosts and hosts <= HF_HOSTS


def test_security_headers():
    h = _headers()
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["Referrer-Policy"] == "no-referrer"  # the model request carries no page URL
    assert "max-age=" in h["Strict-Transport-Security"]
    assert "immutable" in _headers("/assets/(.*)")["Cache-Control"]
