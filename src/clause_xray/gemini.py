"""Shared plumbing for the Gemini API callers: the topic judge (``judge``) and the labeller (``labeller``).

Where this fits: both modules send public clause texts to Google's Gemini API one clause per
request and save every answer at once to a CSV, so a run can stop (Ctrl+C, quota, crash) and
resume later without paying twice. What they share lives here:

- ``load_api_key`` / ``make_client``: the key from the environment or the gitignored ``.env``;
- ``TokenPacer``: stays under a tokens-per-minute and requests-per-minute limit;
- ``call_with_retry``: the retry policy (which HTTP statuses are retried, Retry-After hints,
  which errors stop the run because every later request would fail the same way);
- ``run_resumable``: the append-one-row-at-a-time loop with ``input_hash`` resume, the
  ``--retry-errors`` rewrite, the consecutive-error stop, the clean stop at the daily request
  budget and the progress log;
- ``load_merged``: the merged dataset with ``input_text`` (title + newline + text), the text gbert sees.

What each caller asks and how it reads the answer stays in its own module.

Data sent: only public AGB texts (AGB-DE and the collected shops). Free-tier inputs may be used by
Google to improve its products, so never send user documents through these helpers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from clause_xray.data import REPO_ROOT

log = logging.getLogger(__name__)


# --- API key and client ---------------------------------------------------------------------------


def _env_value(line: str, env_var: str) -> str | None:
    """Value of ``env_var`` in one ``.env`` line, or None.

    Handles the usual shapes: ``NAME=value``, ``export NAME=value``, quoted values, comment
    lines and trailing ``# comments`` after unquoted values (a ``#`` inside quotes is kept).
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export "):
        line = line[len("export "):].lstrip()
    name, sep, value = line.partition("=")
    if not sep or name.strip() != env_var:
        return None
    value = value.strip()
    if value[:1] in ('"', "'"):
        end = value.find(value[0], 1)
        value = value[1:end] if end > 0 else value[1:]
    else:
        value = value.split(" #", 1)[0].strip()
    return value or None


def load_api_key(env_var: str = "GEMINI_API_KEY") -> str:
    """API key from the environment or the gitignored ``.env`` at the repo root. Never logged."""
    if os.environ.get(env_var):
        return os.environ[env_var]
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            value = _env_value(line, env_var)
            if value:
                return value
    raise RuntimeError(f"{env_var} not set (environment or .env at the repo root)")


def make_client(api_key: str | None = None):
    """Gemini client on the v1beta API (the Decisions API lives there; generate_content works too)."""
    from google import genai

    # The SDK's HTTP client logs every request at INFO (one line per clause, thousands per run),
    # which buries our own progress lines. Keep its warnings and errors only.
    for name in ("httpx", "httpx2", "httpcore", "google_genai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return genai.Client(api_key=api_key or load_api_key(), http_options={"api_version": "v1beta"})


# --- pacing ---------------------------------------------------------------------------------------


class TokenPacer:
    """Keeps requests under a tokens-per-minute and a requests-per-minute limit.

    Tracks the input tokens of the last 60 s (from each response's usage) and waits before a
    request whose estimated size would cross the limit. Estimates come from the previous request
    (the fixed part, options and instructions, is most of a request) plus the clause length.
    """

    def __init__(self, tpm: int, rpm: int, window: float = 60.0, clock=time.monotonic, sleep=time.sleep):
        self.tpm, self.rpm, self.window = tpm, rpm, window
        self.clock, self.sleep = clock, sleep
        self.events: deque[tuple[float, int]] = deque()
        self.overhead = 1000  # tokens per request without the clause; corrected after each answer

    def estimate(self, text: str) -> int:
        """Expected input tokens of one request: fixed overhead plus ~3 characters per token
        of German legal text (rough, only used for pacing)."""
        return self.overhead + len(text) // 3

    def wait(self, text: str) -> float:
        """Sleep until a request of this size fits in the window; return the seconds waited."""
        need, waited = self.estimate(text), 0.0
        while True:
            now = self.clock()
            while self.events and now - self.events[0][0] >= self.window:
                self.events.popleft()
            used = sum(t for _, t in self.events)
            if (used + need <= self.tpm and len(self.events) < self.rpm) or not self.events:
                return waited
            pause = self.window - (now - self.events[0][0]) + 0.05
            self.sleep(pause)
            waited += pause

    def record(self, text: str, tokens: int) -> None:
        """Count a finished request in the window and update the overhead estimate."""
        self.events.append((self.clock(), tokens))
        # A failed request reports 0 tokens; learning from it would drag the overhead towards 0
        # and make the pacer overshoot the limit on the next requests.
        if tokens <= 0:
            return
        # Smooth the overhead estimate; clause length varies, the options part does not.
        self.overhead = int(0.8 * self.overhead + 0.2 * max(tokens - len(text) // 3, 0))


# --- retry policy ---------------------------------------------------------------------------------

# Statuses worth retrying: timeout, rate limit, transient server errors. Any other status
# (404 unknown model, 422, 501, ...) would fail the same way for every clause, so it stops the run.
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# Network errors carry no status. Matched by class name so the check works for httpx and
# httpx2 (the SDK uses either) without importing them.
_NETWORK_ERRORS = {"TransportError", "NetworkError", "TimeoutException", "ConnectError", "ReadTimeout",
                   "ConnectTimeout", "RemoteProtocolError"}
MAX_RETRY_AFTER = 120.0  # never sleep longer than this on a server hint


def _status(exc: Exception) -> int | None:
    """HTTP status of an SDK exception (``code`` on google-genai errors), None if it has none."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def _is_network_error(exc: Exception) -> bool:
    """True for connection/timeout errors without an HTTP status (safe to retry)."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    return any(cls.__name__ in _NETWORK_ERRORS for cls in type(exc).__mro__)


def _retry_after(exc: Exception) -> float | None:
    """Seconds the server asks us to wait: the Retry-After header, or Google's RetryInfo
    ``retryDelay`` ("17s") in the error details. None when there is no hint."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        value = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        value = None
    if value is not None:
        try:
            return min(max(float(value), 0.0), MAX_RETRY_AFTER)
        except (TypeError, ValueError):
            pass  # an HTTP date: rare, fall back to the details or our own backoff
    match = re.search(r'"?retryDelay"?\s*:\s*"?(\d+(?:\.\d+)?)s', json.dumps(getattr(exc, "details", None), default=str))
    return min(float(match.group(1)), MAX_RETRY_AFTER) if match else None


class DailyQuotaExhausted(Exception):
    """The API says the per-day request quota is used up. Retrying within minutes cannot help, so
    ``run_resumable`` stops the run cleanly (no error row for the clause) when it sees this."""


# Google's 429 body names the violated quota, e.g. quotaId "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
# or a quotaMetric "..._requests_per_day". Per-minute quotas ("PerMinute") do not match.
_PER_DAY = re.compile(r"per[_ -]?day", re.IGNORECASE)


def _is_daily_quota(exc: Exception) -> bool:
    """True for a 429 whose error details or message name a per-day quota."""
    if _status(exc) != 429:
        return False
    blob = json.dumps(getattr(exc, "details", None), default=str) + " " + str(getattr(exc, "message", "") or exc)
    return bool(_PER_DAY.search(blob))


def call_with_retry(request: Callable[[], object], retries: int = 6, sleep=time.sleep, what: str = "request"):
    """Run ``request()`` with the shared retry policy. Returns ``(response, None)`` on success or
    ``(None, error_dict)`` when the clause has to be recorded as failed.

    - 429 naming a per-day quota: raises ``DailyQuotaExhausted`` at once (a retry within minutes
      would fail the same way; ``run_resumable`` turns it into a clean stop).
    - 408, 429, 5xx (except 501) and network errors: retried with exponential backoff, or
      after the server's Retry-After hint; returned as an error once the retries are used up.
    - 400 (validation or safety block): not retried, returned as an error, so one bad clause
      does not stop the run.
    - Anything else (401/403 bad key, 404 unknown model, other statuses, programming errors):
      raised. Every later request would fail the same way.
    ``sleep`` is injectable so tests do not wait.
    """
    for attempt in range(retries + 1):
        try:
            return request(), None
        except Exception as exc:  # the SDK raises several error classes; sort them by status
            status = _status(exc)
            if status == 400:
                return None, {"error": f"400: {getattr(exc, 'message', exc)}"[:300], "tokens": 0}
            if _is_daily_quota(exc):
                raise DailyQuotaExhausted(f"{what}: per-day quota used up ({str(exc)[:200]})") from exc
            if status not in RETRY_STATUSES and not (status is None and _is_network_error(exc)):
                raise
            if attempt == retries:
                return None, {"error": f"{status or type(exc).__name__}: {exc}"[:300], "tokens": 0}
            hint = _retry_after(exc)
            pause = hint if hint is not None else min(2**attempt * 2, 60)
            log.warning(
                "%s failed (%s), retry %d/%d in %.0fs%s",
                what, status or type(exc).__name__, attempt + 1, retries, pause, " (server hint)" if hint is not None else "",
            )
            sleep(pause)
    raise AssertionError("unreachable")


# --- resumable answers file -----------------------------------------------------------------------


def input_hash(text: str) -> str:
    """Short hash of the text the model saw. A saved answer is reused only while the clause
    text behind its id is unchanged (ids are stable, but a rebuilt dataset can change the text)."""
    return "h" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]  # "h": never parsed as a number


def read_results(path: Path, columns: list[str]) -> pd.DataFrame:
    """Saved answers, or an empty frame with ``columns`` if the file is missing or empty (a run
    stopped before writing its header). Files from before ``input_hash`` existed load without it."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path, dtype={"id": str, "input_hash": str})


def current_rows(saved: pd.DataFrame, hashes: dict[str, str]) -> pd.Series:
    """Which saved rows still match their clause text. Rows without a hash (written before the
    column existed) count as current: we cannot tell, and dropping them would throw away paid
    answers."""
    if "input_hash" not in saved.columns:
        return pd.Series(True, index=saved.index)
    stored = saved["input_hash"]
    expected = saved["id"].astype(str).map(hashes)
    return stored.isna() | expected.isna() | (stored == expected)


def rewrite_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Replace ``path`` with ``frame`` without a moment where the file is half written:
    write a temp file next to it, then swap it in (``os.replace`` is atomic on one volume)."""
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run_resumable(
    frame: pd.DataFrame,
    path: Path,
    columns: list[str],
    ask: Callable[[object, str], dict],
    to_row: Callable[[dict], dict],
    client_factory: Callable[[], object],
    *,
    model: str,
    spec: str,
    name: str,
    what: str = "judge",
    done_verb: str = "judged",
    tpm: int,
    rpm: int,
    rpd: int | None = None,
    limit: int | None = None,
    retry_errors: bool = False,
    log_every: int = 50,
    max_consecutive_errors: int = 5,
    sleep=time.sleep,
) -> pd.DataFrame:
    """Ask the model about every clause of ``frame`` (columns ``id``, ``input_text``), resuming
    from the answers saved in ``path``.

    ``ask(client, text)`` returns a dict with ``tokens`` (input tokens, used for pacing) and either
    ``error`` or the caller's answer fields; ``to_row(out)`` turns a good answer into CSV fields.
    ``client_factory`` is called only when there is something to ask, so a fully resumed run needs
    no key. Answers are appended one row at a time, so stopping the run (or a crash) loses at most
    one request. A saved answer is reused while its clause text is unchanged (``input_hash``);
    answers saved before that column existed are always reused. ``limit`` asks at most that many
    new clauses (a pilot). ``max_consecutive_errors`` failed clauses in a row stop the run with
    RuntimeError (something is wrong for every request, e.g. a bad network); the answers so far
    stay saved. ``retry_errors`` drops saved failed rows first so they are asked again.

    Daily limit: a run sends at most ``rpd`` requests (one per clause; retries inside
    ``call_with_retry`` are not counted, rejected requests do not use the daily quota). When the
    API answers with a per-day 429 (``DailyQuotaExhausted``) the run stops at once. Both are a
    clean stop, not an error: an INFO/WARNING line says to run the same command again tomorrow,
    the saved rows stay as they are, and clauses not yet sent get no row (so no error row and no
    need for ``--retry-errors``). The returned frame then has ``attrs["stopped_for_the_day"]``.

    Returns the saved rows of the clauses in ``frame``, in ``frame`` order (``error`` set on rows
    that failed). Clauses still missing are left out.
    """
    ids = frame["id"].astype(str)
    hashes = dict(zip(ids, frame["input_text"].map(input_hash)))
    done = read_results(path, columns)
    if retry_errors and len(done) and done["error"].notna().any():
        log.info("dropping %d saved failed answers so they are asked again", int(done["error"].notna().sum()))
        done = done[done["error"].isna()]
        rewrite_atomic(done, path)
    current = current_rows(done, hashes)
    stale = set(done.loc[~current, "id"].astype(str))
    if stale:
        log.warning("%d saved answers are for a different clause text (dataset rebuilt?): asking again", len(stale))
    seen = set(done.loc[current, "id"].astype(str))
    missing = frame[~ids.isin(seen)]
    todo = missing if limit is None else missing.head(limit)
    log.info(
        "%s %s: %d clauses, %d already %s, %d to do (model %s, spec %s, file %s)",
        what, name, len(frame), len(frame) - len(missing), done_verb, len(todo), model, spec, path.name,
    )
    over_budget = rpd is not None and len(todo) > rpd
    if over_budget:
        # Counted per run: the API's own day window is unknown to us (it resets at midnight
        # Pacific time), so this run simply sends no more than one day's budget.
        log.info("%d clauses to do exceed the %d requests per day: this run sends %d and stops; "
                 "run the same command again tomorrow to continue", len(todo), rpd, rpd)
        todo = todo.head(rpd)
    stopped_for_the_day = False

    if len(todo):
        client = client_factory()
        pacer = TokenPacer(tpm, rpm, sleep=sleep)
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists() or path.stat().st_size == 0
        # Append with the header already in the file: an older file without ``input_hash`` keeps
        # its columns (new rows then carry no hash) instead of getting misaligned rows.
        fieldnames = columns if new_file else list(pd.read_csv(path, nrows=0).columns)
        if not new_file and "input_hash" not in fieldnames:
            log.info("%s was written before input hashes existed: new rows are saved without one", path.name)
        start, tokens_total, errors, in_a_row, waited = time.time(), 0, 0, 0, 0.0
        with path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            for n, (clause_id, text) in enumerate(zip(todo["id"].astype(str), todo["input_text"]), start=1):
                waited += pacer.wait(text)
                try:
                    out = ask(client, text)
                except DailyQuotaExhausted as exc:
                    # Not an error row: the clause was not answered and is simply asked next time.
                    log.warning("daily request budget reached after %d requests (the API reports the per-day "
                                "quota as used up: %s); run the same command again tomorrow. %d answers of "
                                "this run are saved in %s", n - 1, str(exc)[:160], n - 1 - errors, path.name)
                    stopped_for_the_day = True
                    break
                pacer.record(text, out["tokens"])
                tokens_total += out["tokens"]
                row = {"id": clause_id, "tokens": out["tokens"], "model": model, "spec": spec, "input_hash": hashes[clause_id]}
                if "error" in out:
                    errors += 1
                    in_a_row += 1
                    row["error"] = out["error"]
                    # Failed rows may still carry token counts (e.g. an invalid answer was paid for).
                    row |= {k: v for k, v in out.items() if k.startswith("tokens")}
                    log.warning("clause %s: %s", clause_id, out["error"])
                else:
                    in_a_row = 0
                    row |= to_row(out)
                writer.writerow(row)
                fh.flush()
                if in_a_row >= max_consecutive_errors:
                    raise RuntimeError(
                        f"{in_a_row} clauses in a row failed (last: {out['error'][:120]}); stopping. "
                        f"{n - errors} answers of this run are saved in {path.name}; rerun with "
                        "--retry-errors once the cause is fixed."
                    )
                if n % log_every == 0 or n == len(todo):
                    elapsed = time.time() - start
                    log.info(
                        "  %d/%d %s (%.0f%%), %.0fs elapsed, ~%.0fs left, %d tokens (%.0f/clause), %d errors, %.0fs waited for the rate limit so far",
                        n, len(todo), done_verb, 100 * n / len(todo), elapsed, elapsed / n * (len(todo) - n),
                        tokens_total, tokens_total / n, errors, waited,
                    )
        if over_budget and not stopped_for_the_day:
            log.warning("daily request budget reached after %d requests; run the same command again tomorrow "
                        "(answers so far are saved in %s)", len(todo), path.name)
            stopped_for_the_day = True

    saved = read_results(path, columns)
    saved = saved[current_rows(saved, hashes)].drop_duplicates("id", keep="last")
    order = frame[["id"]].astype({"id": str})
    result = order.merge(saved, on="id", how="inner")
    result.attrs["stopped_for_the_day"] = stopped_for_the_day
    return result


# --- data -----------------------------------------------------------------------------------------


def load_merged(merged_csv: Path | None = None) -> pd.DataFrame:
    """The merged dataset (``data/merged/clauses.csv`` by default) with ``input_text`` built as for
    gbert: title + newline + text (``clean.clean_corpus``), so every model sees identical input."""
    merged = pd.read_csv(merged_csv or REPO_ROOT / "data" / "merged" / "clauses.csv")
    merged["input_text"] = (merged["title"].fillna("") + "\n" + merged["text"]).str.strip()
    return merged
