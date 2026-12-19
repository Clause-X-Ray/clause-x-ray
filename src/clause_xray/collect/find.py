"""Find the AGB page of a website from its homepage HTML.

Where this fits: :mod:`pipeline` fetches a company's homepage, calls :func:`agb_candidates`
and fetches at most :data:`MAX_CANDIDATES` of the returned URLs until one is a German AGB.
No crawling: the homepage footer is where German shops must link their AGB, and the usual
fixed paths (``/agb``) are the fallback.

Pure functions (HTML string in, URLs out), so the ranking is unit-tested offline.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlsplit, urlunsplit

import lxml.html

MAX_CANDIDATES = 3
FALLBACK_PATHS = ("/agb", "/agb.html")

# Link texts, strongest first. "AGB" / "Allgemeine Geschäftsbedingungen" is what consumer
# shops use; "Nutzungsbedingungen" is what apps and platforms use (still contract terms).
_TEXT_SCORES: list[tuple[re.Pattern[str], float]] = [
    (
        re.compile(r"^\s*agbs?\s*$|allgemeine\s+geschäftsbedingungen", re.IGNORECASE),
        3.0,
    ),
    (
        re.compile(
            r"\bagbs?\b|geschäftsbedingungen|geschaeftsbedingungen", re.IGNORECASE
        ),
        2.5,
    ),
    (
        re.compile(
            r"nutzungsbedingungen|vertragsbedingungen|beförderungsbedingungen|teilnahmebedingungen",
            re.IGNORECASE,
        ),
        1.5,
    ),
    (
        re.compile(
            r"terms\s*(?:and|&)\s*conditions|terms\s+of\s+(?:use|service)",
            re.IGNORECASE,
        ),
        1.0,
    ),
]
_HREF_HINT = re.compile(
    r"agb|geschaeftsbedingungen|gesch%c3%a4ftsbedingungen|nutzungsbedingungen|terms",
    re.IGNORECASE,
)
# Terms for business customers, partners or suppliers are not consumer AGB. Privacy and
# cookie pages often sit next to the AGB link and share words ("Bedingungen").
_EXCLUDE = re.compile(
    r"gewerb|geschäftskunden|business|b2b|händler|haendler|partner|affiliate|lieferant|einkauf"
    r"|datenschutz|privacy|cookie|marketplace-seller|verkäufer",
    re.IGNORECASE,
)


def registrable_domain(host: str) -> str:
    """Last two labels of a host ("shop.example.de" -> "example.de").

    Good enough for the .de/.com/... domains in the seed list; it would be wrong for
    multi-part suffixes like .co.uk, which we do not collect.
    """
    host = host.lower().split(":")[0]
    parts = [p for p in host.split(".") if p]
    return ".".join(parts[-2:])


def same_site(url: str, base_url: str) -> bool:
    return registrable_domain(urlsplit(url).netloc) == registrable_domain(
        urlsplit(base_url).netloc
    )


def _clean_url(url: str) -> str:
    """Drop the fragment: "/agb#widerruf" and "/agb" are the same page."""
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, p.path or "/", p.query, ""))


def find_agb_links(html: str, base_url: str) -> list[str]:
    """Rank the links on ``html`` that look like the consumer AGB, best first.

    A link counts only if its *text* (or title/aria-label) looks like AGB; the href adds a
    small bonus. Matching on the href alone picks up product pages like "/magb-lamp".
    Links to PDFs, other sites, mailto/javascript and business/partner terms are left out.
    """
    if not html:
        return []
    try:
        doc = lxml.html.fromstring(html)
    except (ValueError, lxml.etree.ParserError):
        return []
    scored: dict[str, float] = {}
    for a in doc.iter("a"):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        label = " ".join(
            s
            for s in (a.text_content(), a.get("title") or "", a.get("aria-label") or "")
            if s
        )
        label = re.sub(r"\s+", " ", label).strip()
        if not label or len(label) > 80 or _EXCLUDE.search(label):
            continue
        score = next((s for pat, s in _TEXT_SCORES if pat.search(label)), 0.0)
        if score == 0:
            continue
        url = _clean_url(urljoin(base_url, href))
        if not url.startswith(("http://", "https://")) or not same_site(url, base_url):
            continue
        path = urlsplit(url).path.lower()
        if path in ("", "/"):
            continue  # an "AGB" link to the homepage itself (pilot: ab-in-den-urlaub.de)
        if path.endswith(".pdf") or _EXCLUDE.search(path):
            continue
        if _HREF_HINT.search(path):
            score += 0.5
        scored[url] = max(scored.get(url, 0.0), score)
    return [u for u, _ in sorted(scored.items(), key=lambda kv: (-kv[1], len(kv[0])))]


def agb_candidates(
    homepage_html: str, homepage_url: str, limit: int = MAX_CANDIDATES
) -> list[str]:
    """Footer/link candidates first, then the fixed fallback paths; at most ``limit`` URLs."""
    out = find_agb_links(homepage_html, homepage_url)
    origin = f"{urlsplit(homepage_url).scheme}://{urlsplit(homepage_url).netloc}"
    for path in FALLBACK_PATHS:
        u = origin + path
        if u not in out:
            out.append(u)
    return out[:limit]
