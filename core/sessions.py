"""Bounded in-process session store with expiry, plus a simple per-IP rate limiter."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque


class SessionStore:
    def __init__(self, ttl_seconds: int = 3600, max_sessions: int = 200, clock=time.monotonic):
        self.ttl, self.max, self.clock = ttl_seconds, max_sessions, clock
        self._data: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, value: object) -> None:
        with self._lock:
            self._evict()
            self._data[key] = (self.clock(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max:
                self._data.popitem(last=False)

    def get(self, key: str):
        with self._lock:
            self._evict()
            item = self._data.get(key)
            if item is None:
                return None
            self._data[key] = (self.clock(), item[1])  # sliding expiry
            self._data.move_to_end(key)
            return item[1]

    def __len__(self) -> int:
        with self._lock:
            self._evict()
            return len(self._data)

    def _evict(self) -> None:
        now = self.clock()
        for k in [k for k, (t, _) in self._data.items() if now - t > self.ttl]:
            del self._data[k]


class RateLimiter:
    """Allow `limit` calls per `window` seconds per key (sliding window)."""

    def __init__(self, limit: int, window: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True
