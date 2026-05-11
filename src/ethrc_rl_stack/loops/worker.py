from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable, Generic, TypeVar

from ethrc_rl_stack.loops.rate import LoopStats, Rate

T = TypeVar("T") 


class DeadlineMissError(RuntimeError):
    pass


@dataclass
class StampedValue(Generic[T]):
    t: float
    value: T


class LatestValue(Generic[T]):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: StampedValue[T] | None = None

    def put(self, value: T) -> None:
        with self._lock:
            self._value = StampedValue(t=time.time(), value=value)

    def get(self) -> StampedValue[T] | None:
        with self._lock:
            return self._value


class WorkerLoop:
    def __init__(
        self,
        name: str,
        hz: float,
        fn: Callable[[], None],
        stop_event: threading.Event,
        *,
        strict: bool,
        tolerance_ms: float,
        logger: logging.Logger,
    ):
        self.name = name
        self.fn = fn
        self.stop_event = stop_event
        self.strict = strict
        self.tolerance_s = tolerance_ms / 1000.0
        self.logger = logger
        self.rate = Rate(name, hz)
        self.error: BaseException | None = None
        self._last_warn_t = 0.0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def snapshot(self) -> LoopStats:
        return self.rate.snapshot()

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                lag_s = self.rate.wait(self.tolerance_s)
                if lag_s > self.tolerance_s:
                    msg = (
                        f"{self.name} missed {self.rate.hz:.1f}Hz by "
                        f"{lag_s * 1e3:.1f}ms"
                    )
                    if self.strict:
                        raise DeadlineMissError(msg)
                    now = time.perf_counter()
                    if now - self._last_warn_t >= 1.0:
                        self.logger.warning(msg)
                        self._last_warn_t = now

                started = time.perf_counter()
                self.fn()
                self.rate.record_step(time.perf_counter() - started)
        except BaseException as exc:
            self.error = exc
            self.stop_event.set()
