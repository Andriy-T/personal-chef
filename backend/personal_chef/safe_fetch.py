"""Bounded page downloads restricted to public internet addresses.

The URL is chosen by a model that reads visitor text and web pages, so it is
untrusted. Each hop is resolved once, every address is checked, and the connection
goes to that checked address: a second DNS answer cannot redirect it.
"""
import ipaddress
import re
import socket
import time
from urllib.parse import urljoin, urlsplit

import urllib3

MAX_BYTES = 3_000_000
MAX_REDIRECTS = 5
MAX_SECONDS = 20
_PORTS = {"http": 80, "https": 443}
_REDIRECTS = {301, 302, 303, 307, 308}
# Ranges that can carry an IPv4 destination inside an otherwise public IPv6 address.
_EMBEDDED_V4 = [ipaddress.ip_network(n) for n in
                ("::ffff:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32")]


class BlockedURL(ValueError):
    """The destination is not a public web page; retrying cannot help."""


def is_public_address(value):
    ip = ipaddress.ip_address(value)
    if ip.version == 6 and any(ip in network for network in _EMBEDDED_V4):
        return False
    return ip.is_global and not ip.is_multicast


def resolve_public(host, port):
    """Return one checked address. Reject the host if any answer is not public."""
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except UnicodeError:
        raise BlockedURL("invalid host") from None
    addresses = [answer[4][0] for answer in answers]
    if not addresses or not all(is_public_address(address) for address in addresses):
        raise BlockedURL("not a public address")
    # Prefer IPv4: some hosts have no outbound IPv6 route.
    return next((a for a in addresses if ":" not in a), addresses[0])


def _target(url):
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise BlockedURL("invalid URL") from None
    if parts.scheme not in _PORTS or not parts.hostname:
        raise BlockedURL("only http and https pages are allowed")
    if parts.username is not None or parts.password is not None:
        raise BlockedURL("credentials are not allowed")
    if port not in (None, _PORTS[parts.scheme]):
        raise BlockedURL("only the standard web ports are allowed")
    try:
        host = parts.hostname if ":" in parts.hostname else parts.hostname.encode("idna").decode()
    except UnicodeError:
        raise BlockedURL("invalid host") from None
    return parts.scheme, host, (parts.path or "/") + (f"?{parts.query}" if parts.query else "")


def _open(url, headers, timeout):
    scheme, host, path = _target(url)
    port = _PORTS[scheme]
    address = resolve_public(host, port)
    # Connect to the checked address, but verify TLS and send Host for the real name.
    if scheme == "https":
        pool = urllib3.HTTPSConnectionPool(address, port, server_hostname=host, assert_hostname=host)
    else:
        pool = urllib3.HTTPConnectionPool(address, port)
    return pool, pool.request(
        "GET", path, headers={**headers, "Host": f"[{host}]" if ":" in host else host},
        redirect=False, retries=False, preload_content=False,
        timeout=urllib3.Timeout(total=timeout),
    )


def fetch_public_page(url, headers=None):
    """Return page HTML as text, or bytes when the server declares no charset."""
    deadline = time.monotonic() + MAX_SECONDS
    for _ in range(MAX_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("page took too long")
        pool, response = _open(url, headers or {}, min(10, remaining))
        try:
            if response.status in _REDIRECTS and response.headers.get("Location"):
                url = urljoin(url, response.headers["Location"])
                continue
            if response.status >= 400:
                raise RuntimeError(f"HTTP {response.status}")
            body = bytearray()
            for chunk in response.stream(65536, decode_content=True):
                body += chunk
                if len(body) > MAX_BYTES:
                    raise RuntimeError("page is too large")
                if time.monotonic() > deadline:
                    raise TimeoutError("page took too long")
            charset = re.search(r"charset=[\"']?([\w-]+)", response.headers.get("Content-Type", ""), re.I)
            if charset:
                try:
                    return body.decode(charset[1], errors="replace")
                except LookupError:
                    pass
            return bytes(body)
        finally:
            response.close()
            pool.close()
    raise RuntimeError("too many redirects")
