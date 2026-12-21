"""Block and count every network connection of this Python process that leaves the computer.

Where this fits: the desktop app (``clause_xray.desktop``) installs the guard before it
loads anything else, and ``tests/test_desktop.py`` proves with it that classifying a
document makes no external request. "Nothing leaves this computer" is then enforced in the
process, not only promised: a library that tries to phone home (an update check, telemetry,
a model download) gets an error instead of a connection, and the attempt is logged and
counted, so a test or the self-test (``--self-test``) can report the measured number.

What it covers: every socket the Python process opens (``connect``, ``connect_ex``,
``sendto``) and DNS lookups (``getaddrinfo``), because a lookup of an outside host name is
already a request to a DNS server. Loopback (127.0.0.0/8, ::1, "localhost") stays allowed:
the app's own window talks to its own server on 127.0.0.1.

What it does not cover: other processes. The window is drawn by Microsoft Edge WebView2,
which runs in its own processes; the page in it is limited to this server by the
Content-Security-Policy (``app.server.CSP``), and the WebView2 runtime itself is a Windows
component updated by Windows (see docs/app.md, "Offline").

The one exception: :meth:`NetworkGuard.allow` lets the *current thread* reach *one named
host* for the length of a ``with`` block. The desktop app's update check
(``clause_xray.updates``) uses it for api.github.com. Scoped to the thread, not the process,
so nothing else that happens to run at the same moment (the server classifying a document,
a library in another thread) gets through; scoped to the name, so the thread can connect
only to the addresses that name resolved to, not to anything else.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Self

log = logging.getLogger(__name__)

LOOPBACK_NAMES = {"localhost", "localhost.", "ip6-localhost"}


class ExternalConnectionBlocked(OSError):
    """Raised instead of opening a connection to another computer."""


def is_loopback(host: object) -> bool:
    """True for loopback addresses and the name "localhost"; anything else is external."""
    if host is None:
        return True  # getaddrinfo(None, port): the local wildcard, used for binding
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    host = str(host).strip("[]").split("%")[0].lower()
    if host in LOOPBACK_NAMES or host == "":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False  # a host name other than localhost
    # 0.0.0.0 / :: never reach another machine as a connect target.
    return addr.is_loopback or addr.is_unspecified


@dataclass
class NetworkGuard:
    """Patches the ``socket`` module while installed; :attr:`blocked` lists the attempts.

    Each attempt is recorded as "host:port" (a host name or address, never request content).
    """

    blocked: list[str] = field(default_factory=list)
    # Connections let through by allow(), as "host:port" like `blocked`; for the log and tests.
    allowed: list[str] = field(default_factory=list)
    _saved: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Per thread: the host names allow() opened, and the addresses they resolved to.
    _local: threading.local = field(default_factory=threading.local)

    @property
    def installed(self) -> bool:
        return bool(self._saved)

    @contextmanager
    def allow(self, host: str) -> Iterator[None]:
        """Within the block, the calling thread may resolve ``host`` and connect to the
        addresses that lookup returned. Every other thread, and every other host, stays
        blocked. Used for the desktop app's update check only."""
        hosts: set[str] = getattr(self._local, "hosts", set())
        ips: set[str] = getattr(self._local, "ips", set())
        self._local.hosts, self._local.ips = hosts | {host.lower()}, set(ips)
        try:
            yield
        finally:
            self._local.hosts, self._local.ips = hosts, ips

    def _allowed_name(self, host: object) -> bool:
        if not isinstance(host, (str, bytes)):
            return False
        name = host.decode("ascii", "replace") if isinstance(host, bytes) else host
        return name.lower().rstrip(".") in getattr(self._local, "hosts", ())

    def _allowed_address(self, host: object, port: object) -> bool:
        # HTTPS only: the exception is for one HTTPS request, not any service on that host.
        return port == 443 and str(host) in getattr(self._local, "ips", ())

    def _let_through(self, host: object, port: object) -> None:
        where = f"{host}:{port}"
        with self._lock:
            self.allowed.append(where)
        log.debug("Allowed an outgoing connection to %s (update check)", where)

    def _refuse(self, host: object, port: object) -> None:
        where = f"{host}:{port}"
        with self._lock:
            self.blocked.append(where)
        log.warning("Blocked an outgoing connection to %s (the app works offline only)", where)
        raise ExternalConnectionBlocked(f"Network access to {where} is blocked: this app works offline only")

    def install(self) -> NetworkGuard:
        if self.installed:
            return self
        guard = self
        sock_cls = socket.socket
        saved = {
            "connect": sock_cls.connect,
            "connect_ex": sock_cls.connect_ex,
            "sendto": sock_cls.sendto,
            "getaddrinfo": socket.getaddrinfo,
        }

        def target(address):
            # AF_INET/AF_INET6 addresses are tuples (host, port, ...); anything else (e.g. a
            # Unix socket path) is local by nature.
            if isinstance(address, tuple) and address:
                return address[0], address[1] if len(address) > 1 else None
            return None, None

        def connect(self, address):
            host, port = target(address)
            if guard._allowed_address(host, port):
                guard._let_through(host, port)
            elif not is_loopback(host):
                guard._refuse(host, port)
            return saved["connect"](self, address)

        def connect_ex(self, address):
            host, port = target(address)
            if guard._allowed_address(host, port):
                guard._let_through(host, port)
            elif not is_loopback(host):
                guard._refuse(host, port)
            return saved["connect_ex"](self, address)

        def sendto(self, data, *args):
            host, port = target(args[-1]) if args else (None, None)
            if not is_loopback(host):
                guard._refuse(host, port)
            return saved["sendto"](self, data, *args)

        def getaddrinfo(host, port, *args, **kwargs):
            if guard._allowed_name(host):
                # Resolve, then remember the addresses: connect() lets this thread reach
                # exactly these and nothing else.
                infos = saved["getaddrinfo"](host, port, *args, **kwargs)
                guard._local.ips = guard._local.ips | {str(info[4][0]) for info in infos}
                return infos
            if not is_loopback(host):
                guard._refuse(host, port)
            return saved["getaddrinfo"](host, port, *args, **kwargs)

        sock_cls.connect = connect
        sock_cls.connect_ex = connect_ex
        sock_cls.sendto = sendto
        socket.getaddrinfo = getaddrinfo
        self._saved = saved
        log.debug("Network guard installed: only loopback connections are allowed")
        return self

    def uninstall(self) -> None:
        if not self.installed:
            return
        socket.socket.connect = self._saved["connect"]
        socket.socket.connect_ex = self._saved["connect_ex"]
        socket.socket.sendto = self._saved["sendto"]
        socket.getaddrinfo = self._saved["getaddrinfo"]
        self._saved = {}

    def __enter__(self) -> Self:
        return self.install()

    def __exit__(self, *exc) -> None:
        self.uninstall()
