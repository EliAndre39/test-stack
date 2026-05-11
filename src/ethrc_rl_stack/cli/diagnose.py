import argparse
import logging
from pathlib import Path

import yaml

from ethrc_rl_stack.loops.diagnostics import DiagnosticsConfig, run_diagnostics
from ethrc_rl_stack.robot.yams import YamsConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETHRC hardware timing diagnostics")
    parser.add_argument("--config", type=Path, default=Path("configs/teleop.yaml"))
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--skip-cams", action="store_true")
    parser.add_argument("--camera-hz", type=float, default=None)
    parser.add_argument("--control-hz", type=float, default=None)
    parser.add_argument("--joint-hz", type=float, default=None)
    parser.add_argument("--leader-hz", type=float, default=None)
    parser.add_argument("--lag-tolerance-ms", type=float, default=None)
    return parser.parse_args()


def _load_config(path: Path) -> tuple[YamsConfig, DiagnosticsConfig]:
    path = path.resolve()
    base = path.parent
    cfg = yaml.safe_load(path.read_text()) or {}
    yams_cfg = cfg.get("yams", {})
    rate_cfg = cfg.get("rates", {})
    teleop_cfg = cfg.get("teleop", {})
    resolve = lambda p: (base / p).resolve() if not Path(p).is_absolute() else Path(p)
    return (
        YamsConfig(
            root=resolve(yams_cfg.get("root", "../yams-robot-server")),
            arms_config=resolve(yams_cfg.get("arms_config", "../yams-robot-server/configs/arms.yaml")),
            skip_cams=bool(yams_cfg.get("skip_cams", False)),
            reset_can=bool(yams_cfg.get("reset_can", True)),
            set_usb_latency=bool(yams_cfg.get("set_usb_latency", True)),
            free_server_ports=bool(yams_cfg.get("free_server_ports", True)),
        ),
        DiagnosticsConfig(
            status_hz=float(rate_cfg.get("status_hz", 1.0)),
            leader_hz=float(rate_cfg.get("leader_hz", 250.0)),
            joint_read_hz=float(rate_cfg.get("joint_read_hz", 100.0)),
            camera_hz=float(rate_cfg.get("camera_hz", 30.0)),
            control_hz=float(rate_cfg.get("control_hz", 250.0)),
            strict_timing=bool(teleop_cfg.get("strict_timing", False)),
            lag_tolerance_ms=float(teleop_cfg.get("lag_tolerance_ms", 2.0)),
        ),
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    yams_cfg, diag_cfg = _load_config(args.config)

    diag_cfg.duration_s = args.duration_s
    if args.strict:
        diag_cfg.strict_timing = True
    if args.skip_cams:
        yams_cfg.skip_cams = True
    if args.camera_hz is not None:
        diag_cfg.camera_hz = args.camera_hz
    if args.control_hz is not None:
        diag_cfg.control_hz = args.control_hz
    if args.joint_hz is not None:
        diag_cfg.joint_read_hz = args.joint_hz
    if args.leader_hz is not None:
        diag_cfg.leader_hz = args.leader_hz
    if args.lag_tolerance_ms is not None:
        diag_cfg.lag_tolerance_ms = args.lag_tolerance_ms

    run_diagnostics(yams_cfg, diag_cfg)


if __name__ == "__main__":
    main()
