"""Retry, circuit breaker, disk monitoring, graceful shutdown."""
from __future__ import annotations

import functools
import random
import shutil
import signal
import threading
import time
from typing import Callable, TypeVar

from .errors import DiskFullError

T = TypeVar("T")


def retry_with_backoff(max_attempts: int = 5, base_delay: float = 0.1,
                       exponential: bool = True, exceptions=(Exception,),
                       sleep: Callable[[float], None] = time.sleep):
    """Retry decorator with exponential backoff + jitter."""
    def deco(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            last: BaseException | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:
                    last = exc
                    if attempt >= max_attempts:
                        raise
                    delay = base_delay * (2 ** (attempt - 1)) if exponential else base_delay
                    delay = delay * (0.5 + random.random())  # jitter 0.5x-1.5x
                    sleep(delay)
            assert last is not None
            raise last
        return wrapper
    return deco


class CircuitBreaker:
    """Per-provider circuit breaker: CLOSED -> OPEN -> HALF_OPEN -> CLOSED."""

    def __init__(self, name: str, failure_threshold: int = 3, recovery_timeout: float = 30.0):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = 0
        self.state = "CLOSED"
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    def call(self, fn: Callable[..., T], *args, **kwargs) -> T:
        with self._lock:
            if self.state == "OPEN":
                if self._opened_at is not None and (time.time() - self._opened_at) >= self.recovery_timeout:
                    self.state = "HALF_OPEN"
                else:
                    from .errors import ProviderUnavailableError
                    raise ProviderUnavailableError(f"circuit open for {self.name}")
        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                self.failures += 1
                if self.failures >= self.failure_threshold:
                    self.state = "OPEN"
                    self._opened_at = time.time()
            raise
        with self._lock:
            self.failures = 0
            self.state = "CLOSED"
        return result


class DiskSpaceMonitor:
    def __init__(self, path: str = ".", min_free_bytes: int = 100 * 1024 * 1024):
        self.path = path
        self.min_free_bytes = min_free_bytes

    def check(self) -> int:
        free = shutil.disk_usage(self.path).free
        if free < self.min_free_bytes:
            raise DiskFullError(f"only {free} bytes free under {self.path}, need {self.min_free_bytes}")
        return free


class ShutdownFlag:
    """SIGINT/SIGTERM handling. Sets a flag; pipeline checkpoints between batches.

    Never rely on this for durability - checkpoints are the source of truth
    for unexpected termination.
    """

    def __init__(self):
        self._flag = threading.Event()
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        self._installed = True
        try:
            signal.signal(signal.SIGINT, self._handler)
            signal.signal(signal.SIGTERM, self._handler)
        except ValueError:
            pass  # not in main thread (e.g. tests)

    def _handler(self, signum, frame):  # noqa: ANN001
        self._flag.set()

    def is_set(self) -> bool:
        return self._flag.is_set()

    def set(self) -> None:
        self._flag.set()

    def clear(self) -> None:
        self._flag.clear()
