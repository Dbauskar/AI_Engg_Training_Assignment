"""Circuit breaker per component (model or retriever). closed -> open after N consecutive failures -> half_open after the
cool-down (one trial call) -> closed on success / open again on failure. The clock is injectable for tests."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class CircuitBreaker:
    name: str
    failures_to_open: int = 3
    open_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    consecutive_failures: int = 0
    opened_at: float | None = None
    trips: int = 0

    @property
    def state(self) -> str:
        if self.opened_at is None: return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.open_seconds else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        self.consecutive_failures, self.opened_at = 0, None

    def record_failure(self) -> bool:
        """Returns True if this failure opened (or re-opened) the breaker."""
        self.consecutive_failures += 1
        if self.state == "half_open" or self.consecutive_failures >= self.failures_to_open:
            self.opened_at = self.clock(); self.trips += 1; return True
        return False


@dataclass
class BreakerRegistry:
    failures_to_open: int = 3
    open_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    breakers: dict[str, CircuitBreaker] = field(default_factory=dict)

    def get(self, name: str) -> CircuitBreaker:
        if name not in self.breakers:
            self.breakers[name] = CircuitBreaker(name, self.failures_to_open, self.open_seconds, self.clock)
        return self.breakers[name]

    def is_open(self, name: str) -> bool:
        return not self.get(name).allow()

    def states(self) -> dict[str, str]:
        return {n: b.state for n, b in self.breakers.items()}
