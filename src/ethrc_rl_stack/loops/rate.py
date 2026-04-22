from dataclasses import dataclass, replace
import threading
import time


@dataclass
class LoopStats:
    name: str
    hz: float
    started_at: float
    runs: int = 0
    deadline_misses: int = 0
    max_lag_s: float = 0.0
    max_step_s: float = 0.0
    last_lag_s: float = 0.0

    @property
    def actual_hz(self) -> float:
        elapsed = max(time.perf_counter() - self.started_at, 1e-9)
        return self.runs / elapsed


class Rate:
    def __init__(self, name: str, hz: float):
        self.name = name
        self.hz = hz
        self.period_s = 1.0 / hz
        self.next_deadline = time.perf_counter()
        self._lock = threading.Lock()
        self._stats = LoopStats(name=name, hz=hz, started_at=self.next_deadline)

    def wait(self, tolerance_s: float = 0.0) -> float:
        deadline = self.next_deadline
        now = time.perf_counter()
        sleep_s = deadline - now
        if sleep_s > 0:
            time.sleep(sleep_s)
            now = time.perf_counter()

        lag_s = max(0.0, now - deadline)
        with self._lock:
            self._stats.last_lag_s = lag_s
            self._stats.max_lag_s = max(self._stats.max_lag_s, lag_s)
            if lag_s > tolerance_s:
                self._stats.deadline_misses += 1

        self.next_deadline = deadline + self.period_s
        while self.next_deadline <= now:
            self.next_deadline += self.period_s
        return lag_s

    def record_step(self, step_s: float) -> None:
        with self._lock:
            self._stats.runs += 1
            self._stats.max_step_s = max(self._stats.max_step_s, step_s)

    def snapshot(self) -> LoopStats:
        with self._lock:
            return replace(self._stats)
