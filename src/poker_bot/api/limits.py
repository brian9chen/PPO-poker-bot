# Generated with OpenAI Codex; see ATTRIBUTION.md.
from math import ceil
from threading import Lock
from time import monotonic
from collections.abc import Callable


class TokenBucket:
    """Thread-safe, constant-memory limit for one server or session."""

    def __init__(self, per_minute: int, burst: int, *, clock: Callable[[], float] = monotonic):
        if any(type(value) is not int or value <= 0 for value in (per_minute, burst)):
            raise ValueError("rate and burst must be positive integers")
        self.rate = per_minute / 60
        self.capacity = burst
        self.tokens = float(burst)
        self.clock = clock
        self.updated = clock()
        self.lock = Lock()

    def retry_after(self) -> int:
        """Consume one token, or return the seconds until one is available."""
        with self.lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + max(0, now - self.updated) * self.rate)
            self.updated = now
            if self.tokens < 1:
                return max(1, ceil((1 - self.tokens) / self.rate))
            self.tokens -= 1
            return 0
