"""Offline tests for the polite HTTP client (collect/fetch.py) with a mocked session.

No network: ``requests.Session.get`` is replaced by a fake that serves canned answers per
URL, and the clock is fake, so the rate limit is tested without sleeping.
"""

import itertools

import pytest
from requests.structures import CaseInsensitiveDict

from clause_xray.collect import fetch

HTML = "<html><body><p>Allgemeine Geschäftsbedingungen</p></body></html>"


class FakeResponse:
    """The parts of ``requests.Response`` that PoliteClient reads."""

    def __init__(self, status: int = 200, body: str | bytes = "", headers: dict | None = None):
        self.status_code = status
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = CaseInsensitiveDict(headers or {})
        if status == 200 and "content-type" not in self.headers:
            self.headers["content-type"] = "text/html; charset=utf-8"

    @property
    def is_redirect(self) -> bool:
        return self.status_code in (301, 302, 303, 307, 308) and "location" in self.headers

    def iter_content(self, size: int):
        for i in range(0, len(self._body), size):
            yield self._body[i : i + size]

    def close(self) -> None:
        pass


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.now += s


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(fetch.time, "monotonic", c.monotonic)
    monkeypatch.setattr(fetch.time, "sleep", c.sleep)
    return c


def make_client(routes: dict, clock: FakeClock, **kw) -> tuple[fetch.PoliteClient, list]:
    """A client whose session answers from ``routes`` (url -> response or list of responses,
    served in order, the last one repeated). Unknown URLs answer 404. Returns the client and
    the log of (url, time) of every request."""
    client = fetch.PoliteClient(**kw)
    calls: list[tuple[str, float]] = []
    queues = {u: (list(r) if isinstance(r, list) else [r]) for u, r in routes.items()}

    def get(url, **_):
        calls.append((url, clock.now))
        q = queues.get(url)
        if not q:
            return FakeResponse(404)
        return q.pop(0) if len(q) > 1 else q[0]

    client.session.get = get
    return client, calls


def urls(calls) -> list[str]:
    return [u for u, _ in calls]


def test_every_redirect_hop_is_checked_against_its_own_robots(clock):
    routes = {
        "https://a.de/robots.txt": FakeResponse(200, "User-agent: *\nDisallow: /intern\n"),
        "https://a.de/agb": FakeResponse(301, headers={"location": "https://b.de/de/agb"}),
        "https://b.de/robots.txt": FakeResponse(200, "User-agent: *\nDisallow: /*agb\n"),
        "https://b.de/de/agb": FakeResponse(200, HTML),
    }
    client, calls = make_client(routes, clock)
    res = client.get("https://a.de/agb")
    assert not res.ok and res.skip_kind == "robots"
    assert "https://b.de/robots.txt" in urls(calls)
    assert "https://b.de/de/agb" not in urls(calls)  # the disallowed hop is never requested


def test_redirect_into_a_disallowed_path_on_the_same_host_stops(clock):
    routes = {
        "https://a.de/robots.txt": FakeResponse(200, "User-agent: *\nDisallow: /intern\n"),
        "https://a.de/agb": FakeResponse(302, headers={"location": "/intern/agb"}),
        "https://a.de/intern/agb": FakeResponse(200, HTML),
    }
    client, calls = make_client(routes, clock)
    res = client.get("https://a.de/agb")
    assert res.skip_kind == "robots" and "/intern/agb" in res.skip_reason
    assert "https://a.de/intern/agb" not in urls(calls)


def test_allowed_redirect_is_followed(clock):
    routes = {
        "https://a.de/agb": FakeResponse(301, headers={"location": "https://www.a.de/agb"}),
        "https://www.a.de/agb": FakeResponse(200, HTML),
    }
    client, _ = make_client(routes, clock)  # no robots.txt on either host (404): allowed
    res = client.get("https://a.de/agb")
    assert res.ok and res.final_url == "https://www.a.de/agb"


def test_rate_limit_per_host(clock):
    routes = {"https://a.de/1": FakeResponse(200, HTML), "https://a.de/2": FakeResponse(200, HTML)}
    client, calls = make_client(routes, clock, min_interval=2.0)
    client.get("https://a.de/1")
    client.get("https://a.de/2")
    times = [t for _, t in calls]  # robots, tdmrep, /1, /2: all on host a.de
    assert len(times) == 4
    assert all(b - a >= 2.0 for a, b in itertools.pairwise(times))
    # Another host does not wait for a.de.
    before = len(clock.sleeps)
    client._wait_turn("b.de")
    assert len(clock.sleeps) == before


def test_robots_answering_429_disallows_and_is_retried_first(clock):
    routes = {
        "https://a.de/robots.txt": FakeResponse(429),
        "https://a.de/agb": FakeResponse(200, HTML),
    }
    client, calls = make_client(routes, clock, retries=2)
    res = client.get("https://a.de/agb")
    assert res.skip_kind == "robots" and "429" in res.robots
    assert urls(calls).count("https://a.de/robots.txt") == 3  # first try + 2 retries
    assert "https://a.de/agb" not in urls(calls)


def test_page_429_is_retried_after_retry_after(clock):
    routes = {
        "https://a.de/agb": [FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, HTML)],
    }
    client, calls = make_client(routes, clock, backoff=1.0)
    res = client.get("https://a.de/agb")
    assert res.ok
    assert urls(calls).count("https://a.de/agb") == 2
    assert 7.0 in clock.sleeps  # Retry-After honoured (longer than the 1 s backoff)


def test_page_429_with_long_retry_after_gives_up(clock):
    routes = {"https://a.de/agb": FakeResponse(429, headers={"Retry-After": "3600"})}
    client, calls = make_client(routes, clock)
    res = client.get("https://a.de/agb")
    assert not res.ok and res.status == 429 and res.skip_kind == "error"
    assert urls(calls).count("https://a.de/agb") == 1


def test_oversized_robots_txt_disallows(clock):
    big = "User-agent: *\nAllow: /\n" + "#" * (fetch.MAX_ROBOTS_BYTES + 10)
    routes = {
        "https://a.de/robots.txt": FakeResponse(200, big),
        "https://a.de/agb": FakeResponse(200, HTML),
    }
    client, calls = make_client(routes, clock)
    res = client.get("https://a.de/agb")
    assert res.skip_kind == "robots" and "unusable" in res.robots
    assert "https://a.de/agb" not in urls(calls)


def test_robots_txt_redirects_are_followed_several_hops(clock):
    routes = {
        "https://a.de/robots.txt": FakeResponse(301, headers={"location": "https://www.a.de/robots.txt"}),
        "https://www.a.de/robots.txt": FakeResponse(301, headers={"location": "/r/robots.txt"}),
        "https://www.a.de/r/robots.txt": FakeResponse(200, "User-agent: *\nDisallow: /agb\n"),
        "https://a.de/agb": FakeResponse(200, HTML),
    }
    client, calls = make_client(routes, clock)
    assert client.get("https://a.de/agb").skip_kind == "robots"
    assert "https://a.de/agb" not in urls(calls)


def test_run_enforces_one_second_minimum_interval(monkeypatch, tmp_path):
    # The 1 s politeness rule holds for every caller of pipeline.run, not only the CLI.
    from clause_xray.collect import pipeline

    seen = {}

    class Stop(Exception):
        pass

    def fake_client(min_interval):
        seen["min_interval"] = min_interval
        raise Stop

    monkeypatch.setattr(pipeline, "PoliteClient", fake_client)
    with pytest.raises(Stop):
        pipeline.run(limit=1, out_dir=tmp_path, min_interval=0.1)
    assert seen["min_interval"] == 1.0
