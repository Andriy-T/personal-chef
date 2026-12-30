"""Per-visitor demo limits that do not depend on a cookie the visitor can delete.

The web Worker sends the visitor's address in X-Chef-Visitor. It is trusted only
because the service token already proves the request came from the Worker. Addresses
are kept as keyed hashes, in memory, until the UTC day changes. Like DemoBudget,
this is process-local: a restart clears it, so provider limits remain authoritative.
"""
import hashlib
import hmac
import ipaddress
import secrets
from collections import Counter
from datetime import datetime, timezone
from threading import Lock

VISITOR_HEADER = "x-chef-visitor"


class VisitorLimits:
    def __init__(self, daily_turns, concurrent=2, clock=None):
        self.daily_turns = daily_turns
        self.concurrent = concurrent
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._secret = secrets.token_bytes(32)
        self._lock = Lock()
        self._day = None
        self._turns = Counter()
        self._active = Counter()

    def identify(self, address):
        """Hash an address, or return None when it is missing or malformed."""
        try:
            ip = ipaddress.ip_address((address or "").strip())
        except ValueError:
            return None
        if ip.version == 6:
            # One home connection usually controls a whole /64.
            ip = ip.ipv4_mapped or ipaddress.IPv6Network((int(ip), 64), strict=False).network_address
        return hmac.new(self._secret, str(ip).encode(), hashlib.sha256).hexdigest()

    def _roll(self):
        day = self._clock().date()
        if day != self._day:
            self._day = day
            self._turns.clear()

    def used(self, visitor):
        with self._lock:
            self._roll()
            return self._turns.get(visitor, 0)

    def exhausted(self, visitor):
        return visitor is not None and self.used(visitor) >= self.daily_turns

    def start(self, visitor, demo):
        """Reserve a turn. Return "busy" or "limit" when refused, otherwise None."""
        if visitor is None:
            return None
        with self._lock:
            self._roll()
            if self._active[visitor] >= self.concurrent:
                return "busy"
            if demo and self._turns[visitor] >= self.daily_turns:
                return "limit"
            self._active[visitor] += 1
            if demo:
                self._turns[visitor] += 1  # Failed attempts count, as in the session limit.
            return None

    def finish(self, visitor):
        if visitor is None:
            return
        with self._lock:
            self._active[visitor] -= 1
            if self._active[visitor] <= 0:
                del self._active[visitor]
