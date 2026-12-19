"""Polite HTTP client for the collector: rate limit, retries, robots/TDM check on every hop.

Where this fits: :mod:`pipeline` fetches a homepage and one or a few AGB candidate URLs per
company through :class:`PoliteClient`. Every request goes through :meth:`PoliteClient.get`,
which enforces the fetching rules, so the pipeline cannot forget one:

- generic User-Agent without personal data (:data:`policy.USER_AGENT`),
- at most one request per ``min_interval`` seconds per host (default 2 s, the rule is 1 s),
- timeouts, at most ``retries`` retries with exponential backoff on 429/5xx/connection errors,
  honouring ``Retry-After`` (capped),
- robots.txt and ``/.well-known/tdmrep.json`` checked for *every* URL requested, including
  each redirect hop. Redirects are followed by hand for that reason: ``requests`` would
  follow them silently to a path or host whose robots.txt we never read.
- the ``TDM-Reservation`` header and ``<meta name="tdm-reservation">`` checked on the answer.

robots.txt and tdmrep.json are fetched once per host and cached for the run. A robots.txt
that cannot be used (no answer, larger than :data:`MAX_ROBOTS_BYTES`, still redirecting after
:data:`MAX_REDIRECTS` hops) counts as "disallow all", never as an empty file that allows all.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import requests

from clause_xray.collect import policy

log = logging.getLogger(__name__)

MAX_BYTES = 5_000_000  # an AGB page is < 1 MB; anything far bigger is not what we want
# RFC 9309 asks crawlers to parse at least 500 KiB of robots.txt. Rather than parse a cut-off
# prefix (whose missing rules might disallow our path), a larger file means: stay out.
MAX_ROBOTS_BYTES = 500 * 1024
MAX_REDIRECTS = 5
RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    """Outcome of one :meth:`PoliteClient.get`. ``skip_reason`` set means: do not use it."""

    url: str
    final_url: str = ""
    status: int | None = None
    html: str = ""
    robots: str = ""
    tdm: str = ""
    skip_reason: str | None = None
    skip_kind: str | None = None  # robots | tdm | error (for the summary table)
    headers: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return (
            self.skip_reason is None
            and self.status is not None
            and 200 <= self.status < 300
        )


def _origin(url: str) -> str:
    p = urlsplit(url)
    return f"{p.scheme}://{p.netloc}"


_META_CHARSET = re.compile(r"""<meta[^>]+charset=["']?([\w-]+)""", re.IGNORECASE)


def decode_html(content: bytes, content_type: str = "") -> str:
    """Decode HTML bytes: header charset, else the charset declared in the page, else UTF-8
    if the bytes are valid UTF-8, else Windows-1252.

    Not ``resp.text``/``resp.apparent_encoding``: the body was read as a stream, and requests
    raises "content already consumed" when it tries to read it again (pilot run: ionos.de,
    notebooksbilliger.de). requests would also assume ISO-8859-1 for a header without
    charset, which garbles umlauts on UTF-8 pages.
    """
    m = re.search(r"charset=[\"']?([\w-]+)", content_type, re.IGNORECASE)
    enc = m.group(1) if m else None
    if not enc:
        # <meta charset="..."> or <meta http-equiv="Content-Type" content="...; charset=...">
        m = _META_CHARSET.search(content[:4096].decode("ascii", "ignore"))
        enc = m.group(1) if m else None
    if not enc:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            enc = "cp1252"
    try:
        return content.decode(enc, errors="replace")
    except LookupError:
        return content.decode("utf-8", errors="replace")


class PoliteClient:
    def __init__(
        self,
        min_interval: float = 2.0,
        timeout: float = 20.0,
        retries: int = 2,
        backoff: float = 3.0,
        max_retry_after: float = 30.0,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": policy.USER_AGENT,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                "Accept-Language": "de-DE,de;q=0.9",
            }
        )
        self.min_interval = min_interval
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.max_retry_after = max_retry_after
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, tuple[int | None, str]] = {}
        self._tdmrep: dict[str, str | None] = {}
        self.n_requests = 0

    # -- low level ---------------------------------------------------------------------

    def _wait_turn(self, host: str) -> None:
        last = self._last_request.get(host)
        if last is not None:
            wait = self.min_interval - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_request[host] = time.monotonic()

    def _raw_get(
        self, url: str, max_bytes: int = MAX_BYTES
    ) -> tuple[requests.Response | None, bytes, str | None]:
        """One GET without following redirects, with rate limit and retries.

        Returns (response, body, error). The body is read up to ``max_bytes`` only; a larger
        answer comes back as (response, b"", "response larger than ...").
        """
        host = urlsplit(url).netloc
        error = None
        for attempt in range(self.retries + 1):
            self._wait_turn(host)
            self.n_requests += 1
            try:
                resp = self.session.get(
                    url, timeout=self.timeout, allow_redirects=False, stream=True
                )
                body = b""
                for chunk in resp.iter_content(65536):
                    body += chunk
                    if len(body) > max_bytes:
                        resp.close()
                        return (
                            resp,
                            b"",
                            f"response larger than {max_bytes // 1000} kB",
                        )
                log.debug("GET %s -> %d (%d bytes)", url, resp.status_code, len(body))
                if resp.status_code not in RETRY_STATUS or attempt == self.retries:
                    return resp, body, None
                delay = self.backoff * 2**attempt
                ra = resp.headers.get("Retry-After", "")
                if ra.isdigit():
                    delay = max(delay, float(ra))
                if delay > self.max_retry_after:
                    # A long Retry-After means "come back much later", not "retry now".
                    return resp, body, None
                log.debug("  %d, retrying in %.0fs", resp.status_code, delay)
            except requests.RequestException as e:
                error = f"{type(e).__name__}: {str(e)[:160]}"
                log.debug("GET %s failed: %s", url, error)
                if attempt == self.retries:
                    return None, b"", error
                delay = self.backoff * 2**attempt
            time.sleep(delay)
        return None, b"", error

    # -- policy -------------------------------------------------------------------------

    def robots_allows(self, url: str) -> tuple[bool, str]:
        """Whether robots.txt of ``url``'s host allows it (fetched once per origin)."""
        origin = _origin(url)
        if origin not in self._robots:
            target = origin + "/robots.txt"
            resp, body, error = self._raw_get(target, MAX_ROBOTS_BYTES)
            # Redirects (http -> https, to www.) are followed up to MAX_REDIRECTS hops, as
            # RFC 9309 asks (at least five). A robots.txt still redirecting after that is
            # passed on as a 3xx status, which robots_decision treats as disallow.
            for _ in range(MAX_REDIRECTS):
                if resp is None or not (resp.is_redirect and resp.headers.get("location")):
                    break
                target = urljoin(target, resp.headers["location"])
                resp, body, error = self._raw_get(target, MAX_ROBOTS_BYTES)
            if resp is None or error:
                # No answer, or an answer we could not read in full (over the size limit):
                # status None = "unusable", i.e. disallow all. An empty body here would
                # otherwise parse as "no rules" and allow everything.
                log.debug("robots.txt of %s unusable: %s", origin, error)
                self._robots[origin] = (None, "")
            else:
                self._robots[origin] = (
                    resp.status_code,
                    body.decode("utf-8", "replace") if body else "",
                )
        status, text = self._robots[origin]
        return policy.robots_decision(status, text, url)

    def tdmrep_reserved(self, url: str) -> bool:
        origin = _origin(url)
        if origin not in self._tdmrep:
            resp, body, _ = self._raw_get(origin + "/.well-known/tdmrep.json")
            ok = resp is not None and resp.status_code == 200
            # Some sites answer every unknown path with their HTML homepage (200): only a
            # JSON-looking body counts as a tdmrep file.
            text = body.decode("utf-8", "replace").strip() if ok else ""
            self._tdmrep[origin] = text if text[:1] in ("[", "{") else None
        return policy.tdmrep_reserved(self._tdmrep[origin], url)

    # -- public ------------------------------------------------------------------------

    def get(self, url: str) -> FetchResult:
        """Fetch ``url`` if every hop is allowed; follow up to MAX_REDIRECTS redirects."""
        res = FetchResult(url=url)
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            allowed, why = self.robots_allows(current)
            res.robots = why
            if not allowed:
                res.skip_reason, res.skip_kind = f"robots: {why} ({current})", "robots"
                return res
            if self.tdmrep_reserved(current):
                res.tdm = "reserved by tdmrep.json"
                res.skip_reason, res.skip_kind = (
                    f"TDM opt-out: tdmrep.json reserves {current}",
                    "tdm",
                )
                return res
            resp, body, error = self._raw_get(current)
            if resp is None:
                res.skip_reason, res.skip_kind = f"error: {error}", "error"
                return res
            res.status, res.final_url = resp.status_code, current
            res.headers = dict(resp.headers)
            if policy.tdm_header_reserved(resp.headers):
                res.tdm = "TDM-Reservation header"
                res.skip_reason, res.skip_kind = (
                    "TDM opt-out: TDM-Reservation header",
                    "tdm",
                )
                return res
            if resp.is_redirect and resp.headers.get("location"):
                current = urljoin(current, resp.headers["location"])
                continue
            if error:
                res.skip_reason, res.skip_kind = f"error: {error}", "error"
                return res
            if not 200 <= resp.status_code < 300:
                res.skip_reason, res.skip_kind = (
                    f"error: HTTP {resp.status_code}",
                    "error",
                )
                return res
            ctype = resp.headers.get("content-type", "").lower()
            if "html" not in ctype and "xml" not in ctype:
                res.skip_reason, res.skip_kind = (
                    f"error: not HTML ({ctype or 'no content type'})",
                    "error",
                )
                return res
            res.html = decode_html(body, resp.headers.get("content-type", ""))
            if policy.tdm_meta_reserved(res.html):
                res.tdm = "tdm-reservation meta tag"
                res.skip_reason, res.skip_kind = (
                    "TDM opt-out: tdm-reservation meta tag",
                    "tdm",
                )
                return res
            res.tdm = res.tdm or "no reservation found"
            return res
        res.skip_reason, res.skip_kind = "error: too many redirects", "error"
        return res
