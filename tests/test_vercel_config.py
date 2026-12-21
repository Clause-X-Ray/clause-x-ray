"""The Vercel config of the browser version (vercel.json, docs/deploy-vercel.md).

The privacy promise of the browser build ("the document stays in the browser") is enforced
by the Content-Security-Policy: the page may connect only to itself and to Hugging Face, where
the model download goes through. These tests keep it that way: no analytics, no CDN, no other
origin, and the build really is the browser build.
"""

from __future__ import annotations

import json
import re

from clause_xray.data import REPO_ROOT

CONFIG = json.loads((REPO_ROOT / "vercel.json").read_text(encoding="utf-8"))
# huggingface.co answers the model request with a redirect to a CDN host that changes by
# region and over time (2026-12-20: us.aws.cdn.hf.co; earlier cdn-lfs*.hf.co, cas-bridge.xethub
# .hf.co), so subdomains of Hugging Face's two domains are allowed, and nothing else.
HF_HOSTS = {
    "https://huggingface.co",
    "https://*.huggingface.co",
    "https://*.hf.co",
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
    # The only wildcards: subdomains of Hugging Face's own domains, in connect-src.
    wild = {v for values in csp.values() for v in values if "*" in v}
    assert wild == {"https://*.huggingface.co", "https://*.hf.co"}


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


def test_search_engine_files_and_meta_tags():
    """robots.txt and sitemap.xml point to the web version; the page describes itself."""
    public = REPO_ROOT / "frontend" / "public"
    robots = (public / "robots.txt").read_text(encoding="utf-8")
    assert "Allow: /" in robots and "Sitemap: https://clause-xray.omartra.de/sitemap.xml" in robots
    assert "<loc>https://clause-xray.omartra.de/</loc>" in (public / "sitemap.xml").read_text(encoding="utf-8")
    index = (REPO_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert '<meta name="description"' in index and 'rel="canonical"' in index
    # Same start-page title in the HTML and in the app (App.tsx replaces it at run time).
    title = re.search(r"<title>(.*)</title>", index)[1]
    de = json.loads((REPO_ROOT / "frontend" / "src" / "i18n" / "de.json").read_text(encoding="utf-8"))
    assert de["pageTitle"]["app"] == title
    assert "Clause X-ray" in title
