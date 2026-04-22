from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import time
from typing import Any

from ethrc_rl_stack.data.record import JsonlRecorder
from ethrc_rl_stack.loops.worker import LatestValue, WorkerLoop
from ethrc_rl_stack.robot.yams import YamsConfig, connect_yams

logger = logging.getLogger(__name__)


@dataclass
class TeleopRates:
    leader_hz: float = 250.0
    joint_read_hz: float = 100.0
    camera_hz: float = 30.0
    control_hz: float = 250.0
    save_hz: float = 30.0
    status_hz: float = 2.0


@dataclass
class TeleopConfig:
    rates: TeleopRates
    align_duration_s: float = 1.0
    strict_timing: bool = False
    lag_tolerance_ms: float = 2.0
    output_dir: Path = Path("outputs/teleop")


def _status_line(workers: list[WorkerLoop]) -> str:
    parts = []
    for worker in workers:
        stats = worker.snapshot()
        parts.append(
            f"{stats.name} target={stats.hz:.1f}Hz actual={stats.actual_hz:.1f}Hz "
            f"miss={stats.deadline_misses} lag={stats.max_lag_s * 1e3:.1f}ms "
            f"step={stats.max_step_s * 1e3:.1f}ms"
        )
    return " | ".join(parts)


def run_teleop(yams_cfg: YamsConfig, cfg: TeleopConfig) -> None:
    output_dir = cfg.output_dir / time.strftime("%Y%m%d_%H%M%S")
    stop_event = threading.Event()
    session = connect_yams(yams_cfg)
    session.align_to_leader(duration=cfg.align_duration_s)

    leader_action = LatestValue[dict[str, float]]()
    joint_obs = LatestValue[dict[str, Any]]()
    camera_obs = LatestValue[dict[str, Any]]()
    executed_action = LatestValue[dict[str, Any]]()
    recorder = JsonlRecorder(output_dir)

    def read_leader() -> None:
        leader_action.put(session.leader.get_action())

    def read_joints() -> None:
        joint_obs.put(session.follower.get_observation(with_cameras=False))

    def read_cameras() -> None:
        frames = {
            name: cam.async_read()
            for name, cam in session.follower.cameras.items()
        }
        camera_obs.put(frames)

    def send_control() -> None:
        stamped = leader_action.get()
        if stamped is None:
            return
        executed_action.put(session.follower.send_action(stamped.value))

    def save_snapshot() -> None:
        leader = leader_action.get()
        joints = joint_obs.get()
        executed = executed_action.get()
        cameras = camera_obs.get()
        row = {
            "wall_time": time.time(),
            "leader": leader.value if leader else None,
            "joints": joints.value if joints else None,
            "executed": executed.value if executed else None,
            "cameras": cameras.value if cameras else None,
        }
        recorder.append(row)

    workers = [
        WorkerLoop(
            "leader",
            cfg.rates.leader_hz,
            read_leader,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
        WorkerLoop(
            "joints",
            cfg.rates.joint_read_hz,
            read_joints,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
        WorkerLoop(
            "control",
            cfg.rates.control_hz,
            send_control,
            stop_event,
            strict=cfg.strict_timing,
            tolerance_ms=cfg.lag_tolerance_ms,
            logger=logger,
        ),
    ]
    if cfg.rates.camera_hz > 0 and not yams_cfg.skip_cams and session.follower.cameras:
        workers.append(
            WorkerLoop(
                "cameras",
                cfg.rates.camera_hz,
                read_cameras,
                stop_event,
                strict=cfg.strict_timing,
                tolerance_ms=cfg.lag_tolerance_ms,
                logger=logger,
            )
        )
    if cfg.rates.save_hz > 0:
        workers.append(
            WorkerLoop(
                "save",
                cfg.rates.save_hz,
                save_snapshot,
                stop_event,
                strict=False,
                tolerance_ms=cfg.lag_tolerance_ms,
                logger=logger,
            )
        )

    for worker in workers:
        worker.start()

    last_status_t = 0.0
    error: BaseException | None = None
    try:
        while not stop_event.is_set():
            time.sleep(0.1)
            for worker in workers:
                if worker.error is not None:
                    error = worker.error
                    stop_event.set()
                    break
            if cfg.rates.status_hz <= 0:
                continue
            now = time.perf_counter()
            if now - last_status_t >= 1.0 / cfg.rates.status_hz:
                logger.info(_status_line(workers))
                last_status_t = now
    except KeyboardInterrupt:
        logger.info("Stopping teleop...")
        stop_event.set()
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=1.0)
        recorder.close()
        session.close()

    if error is not None:
        raise error
