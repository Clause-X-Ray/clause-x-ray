"""Decide whether a URL may be fetched: robots.txt and text-and-data-mining (TDM) opt-outs.

Where this fits: :mod:`clause_xray.collect.http` calls these functions before every request
(and again for every redirect hop), and :mod:`pipeline` checks page texts with
:func:`tdm_text_reason`. Everything here is pure (strings in, decisions out), so the rules
can be unit-tested without network.

Why TDM matters: § 44b UrhG (Art. 4 DSM Directive) allows text and data mining of lawfully
accessible works *unless* the rightholder reserves it in machine-readable form. We honour
every signal we can find, and some that are not strictly machine-readable (a plain-language
statement), because a false "allowed" is worse than a skipped site:
- ``TDM-Reservation: 1`` HTTP header (W3C TDMRep),
- ``/.well-known/tdmrep.json`` with a matching rule that reserves,
- ``<meta name="tdm-reservation" content="1">`` in the HTML,
- statements such as "Text und Data Mining ... vorbehalten / untersagt" or a § 44b reservation.

robots.txt is applied to the exact URL with our User-Agent. An unreadable robots.txt is
treated conservatively (see :func:`robots_decision`).
"""

from __future__ import annotations

import fnmatch
import json
import re
import urllib.robotparser
from collections.abc import Mapping
from urllib.parse import urlsplit

USER_AGENT = "clause-xray-research/0.1"
# The token robots.txt rules are matched against (the product name, without version).
ROBOTS_AGENT = "clause-xray-research"


# ---------------------------------------------------------------------------
# robots.txt
# ---------------------------------------------------------------------------


def robots_decision(
    status: int | None, body: str | None, url: str, agent: str = ROBOTS_AGENT
) -> tuple[bool, str]:
    """Return ``(allowed, reason)`` for ``url`` given the robots.txt response of its host.

    ``status`` is the HTTP status of ``/robots.txt`` (None if the request failed).
    The rules follow RFC 9309, with one deliberately stricter choice:
    - 2xx: parse and apply the rules for ``agent`` (falling back to ``*``).
    - 401/403: the site refuses to show its rules: disallow everything (RFC 9309 says
      "unavailable", which would allow; but a site that blocks our robots.txt request
      will block the page too, and we do not want to fetch against an unknown will).
    - other 4xx (404, 410): no rules, everything allowed.
    - 5xx or no response: unreachable, disallow everything (as RFC 9309 says).
    """
    if status is None:
        return False, "robots.txt unreachable (treated as disallow all)"
    if 200 <= status < 300:
        rp = urllib.robotparser.RobotFileParser()
        rp.parse((body or "").splitlines())
        if rp.can_fetch(agent, url):
            return True, "allowed by robots.txt"
        return False, f"disallowed by robots.txt for {urlsplit(url).path or '/'}"
    if status in (401, 403):
        return False, f"robots.txt returned {status} (treated as disallow all)"
    if 400 <= status < 500:
        return True, f"no robots.txt ({status})"
    return False, f"robots.txt returned {status} (treated as disallow all)"


# ---------------------------------------------------------------------------
# TDM reservation: header, tdmrep.json, meta tag
# ---------------------------------------------------------------------------


def tdm_header_reserved(headers: Mapping[str, str]) -> bool:
    """True if the response carries ``TDM-Reservation: 1`` (header names are case-insensitive)."""
    for k, v in headers.items():
        if k.lower() == "tdm-reservation" and str(v).strip() == "1":
            return True
    return False


_META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_ATTR = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")


def tdm_meta_reserved(html: str) -> bool:
    """True if the HTML has ``<meta name="tdm-reservation" content="1">`` (any attribute order).

    A regex over ``<meta>`` tags instead of a full parse: it runs on every fetched page and
    must not depend on the page being well-formed.
    """
    for tag in _META_TAG.findall(html or ""):
        attrs = {
            m.group(1).lower(): (m.group(2) or m.group(3) or m.group(4) or "")
            for m in _ATTR.finditer(tag)
        }
        if (
            attrs.get("name", "").strip().lower() == "tdm-reservation"
            and attrs.get("content", "").strip() == "1"
        ):
            return True
    return False


def _location_matches(pattern: str, path: str) -> bool:
    """TDMRep ``location`` patterns: path prefix patterns with ``*`` wildcards, ``$`` anchors the end."""
    if not pattern:
        return False
    anchored = pattern.endswith("$")
    pat = pattern[:-1] if anchored else pattern
    if not pat.startswith("/"):
        pat = "/" + pat
    regex = fnmatch.translate(pat)  # '*' -> '.*'; ends with \Z
    if not anchored:
        regex = regex.replace(r"\Z", "")
    return re.match(regex, path) is not None


def tdmrep_reserved(tdmrep_body: str | None, url: str) -> bool:
    """True if ``/.well-known/tdmrep.json`` reserves TDM for the path of ``url``.

    The file is a JSON list of rules ``{"location": "/path*", "tdm-reservation": 1, ...}``.
    The first rule whose location matches decides (W3C TDMRep). An unparsable file is
    treated as *reserved*: the site clearly meant to say something about TDM, and we cannot
    tell what, so we stay out.
    """
    if not tdmrep_body:
        return False
    try:
        rules = json.loads(tdmrep_body)
    except ValueError:
        return True
    if isinstance(rules, dict):
        rules = [rules]
    if not isinstance(rules, list):
        return True
    path = urlsplit(url).path or "/"
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if _location_matches(str(rule.get("location", "")), path):
            return str(rule.get("tdm-reservation", "0")).strip() == "1"
    return False


# ---------------------------------------------------------------------------
# TDM reservation stated in plain language
# ---------------------------------------------------------------------------

# A mention of TDM (or of § 44b UrhG / Art. 4 DSM Directive) ...
_TDM_MENTION = re.compile(
    r"text\s*(?:-|und|and|&)?\s*(?:-\s*)?data[\s-]*mining"
    r"|\btdm\b"
    r"|§\s*44\s*b\s*(?:abs\.?\s*3\s*)?urhg"
    r"|art(?:ikel|icle|\.)?\s*4\s*(?:abs\.?\s*3\s*|\(3\)\s*)?(?:der\s+|of\s+the\s+)?(?:dsm|richtlinie\s*\(?eu\)?\s*2019/790|directive\s*\(?eu\)?\s*2019/790)",
    re.IGNORECASE,
)
# ... close to words that reserve or forbid it. Both must appear within a short window, so
# an AGB that merely mentions "data mining" in an unrelated sentence is not counted.
_TDM_RESERVE = re.compile(
    r"vorbehalt|vorbehalten|untersagt|nicht\s+gestattet|nicht\s+erlaubt|unzulässig|verboten"
    r"|ausgeschlossen|widersprech|widerspricht|opt[\s-]?out"
    # split verb: "Wir behalten uns ... vor", "Die X GmbH behält sich ... vor"
    r"|behalten\s+(?:wir\s+)?(?:uns|sich)|behält\s+sich"
    r"|reserv|prohibit|not\s+permitted|forbidden|expressly\s+excluded",
    re.IGNORECASE,
)
_TDM_WINDOW = 250


def tdm_text_reason(text: str | None) -> str | None:
    """Return the matching snippet if ``text`` states a TDM reservation, else None.

    Deliberately over-inclusive: a false positive costs one site, a false negative means
    using text against the rightholder's stated will.
    """
    if not text:
        return None
    for m in _TDM_MENTION.finditer(text):
        lo, hi = max(0, m.start() - _TDM_WINDOW), m.end() + _TDM_WINDOW
        if _TDM_RESERVE.search(text, lo, hi):
            snippet = re.sub(
                r"\s+", " ", text[max(0, m.start() - 60) : m.end() + 60]
            ).strip()
            return f"TDM reservation statement: '...{snippet}...'"
    return None
