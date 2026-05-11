from dataclasses import dataclass
import logging
import threading
import time
from typing import Any

from ethrc_rl_stack.loops.worker import WorkerLoop
from ethrc_rl_stack.robot.yams import YamsConfig, connect_yams

logger = logging.getLogger(__name__)


@dataclass
class DiagnosticsConfig:
    duration_s: float = 20.0
    status_hz: float = 1.0
    lag_tolerance_ms: float = 2.0
    strict_timing: bool = False
    leader_hz: float = 250.0
    joint_read_hz: float = 100.0
    control_hz: float = 250.0
    camera_hz: float = 30.0


def _status_line(workers: list[WorkerLoop]) -> str:
    parts = []
    for worker in workers:
        stats = worker.snapshot()
        miss_rate = 100.0 * stats.deadline_misses / max(stats.runs, 1)
        parts.append(
            f"{stats.name} target={stats.hz:.1f}Hz actual={stats.actual_hz:.1f}Hz "
            f"miss={stats.deadline_misses} ({miss_rate:.1f}%) "
            f"lag_max={stats.max_lag_s * 1e3:.1f}ms step_max={stats.max_step_s * 1e3:.1f}ms"
        )
    return " | ".join(parts)


def run_diagnostics(yams_cfg: YamsConfig, cfg: DiagnosticsConfig) -> None:
    stop_event = threading.Event()
    error: BaseException | None = None
    session = connect_yams(yams_cfg)

    def read_leader() -> None:
        session.leader.get_action()

    def read_joints() -> None:
        session.follower.get_observation(with_cameras=False)

    def send_control_hold() -> None:
        # Keep follower at current pose to measure control-path timing safely.
        session.follower.send_action(session.follower.get_action())

    workers = [
        WorkerLoop(
            "leader",
            cfg.leader_hz,
            read_leader,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
        WorkerLoop(
            "joints",
            cfg.joint_read_hz,
            read_joints,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
        WorkerLoop(
            "control_hold",
            cfg.control_hz,
            send_control_hold,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
    ]

    if cfg.camera_hz > 0 and not yams_cfg.skip_cams and session.follower.cameras:
        for name, cam in session.follower.cameras.items():
            workers.append(
                WorkerLoop(
                    f"cam:{name}",
                    cfg.camera_hz,
                    cam.async_read,
                    stop_event,
                    strict=cfg.strict_timing,
                    tolerance_ms=cfg.lag_tolerance_ms,
                    logger=logger,
                )
            )

    for worker in workers:
        worker.start()

    started = time.perf_counter()
    last_status_t = 0.0
    try:
        while not stop_event.is_set():
            time.sleep(0.1)
            for worker in workers:
                if worker.error is not None:
                    error = worker.error
                    stop_event.set()
                    break

            now = time.perf_counter()
            if cfg.status_hz > 0 and now - last_status_t >= 1.0 / cfg.status_hz:
                logger.info(_status_line(workers))
                last_status_t = now

            if now - started >= cfg.duration_s:
                stop_event.set()
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=1.0)
        session.close()

    logger.info("Diagnostics summary: %s", _status_line(workers))
    if error is not None:
        raise error
