import argparse
import logging
from pathlib import Path

import yaml

from ethrc_rl_stack.loops.teleop import TeleopConfig, TeleopRates, run_teleop
from ethrc_rl_stack.robot.yams import YamsConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ETHRC teleop loop")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/teleop.yaml"),
        help="Path to the teleop config YAML.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop on the first deadline miss above tolerance.",
    )
    parser.add_argument(
        "--skip-cams",
        action="store_true",
        help="Start teleop without cameras.",
    )
    return parser.parse_args()


def _load_config(path: Path) -> tuple[YamsConfig, TeleopConfig]:
    path = path.resolve()
    base = path.parent
    cfg = yaml.safe_load(path.read_text()) or {}
    yams_cfg = cfg.get("yams", {})
    teleop_cfg = cfg.get("teleop", {})
    rate_cfg = cfg.get("rates", {})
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
        TeleopConfig(
            rates=TeleopRates(
                leader_hz=float(rate_cfg.get("leader_hz", 250.0)),
                joint_read_hz=float(rate_cfg.get("joint_read_hz", 100.0)),
                camera_hz=float(rate_cfg.get("camera_hz", 30.0)),
                control_hz=float(rate_cfg.get("control_hz", 250.0)),
                save_hz=float(rate_cfg.get("save_hz", 30.0)),
                status_hz=float(rate_cfg.get("status_hz", 2.0)),
            ),
            align_duration_s=float(teleop_cfg.get("align_duration_s", 1.0)),
            strict_timing=bool(teleop_cfg.get("strict_timing", False)),
            lag_tolerance_ms=float(teleop_cfg.get("lag_tolerance_ms", 2.0)),
            output_dir=resolve(teleop_cfg.get("output_dir", "outputs/teleop")),
        ),
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    yams_cfg, teleop_cfg = _load_config(args.config)
    if args.strict:
        teleop_cfg.strict_timing = True
    if args.skip_cams:
        yams_cfg.skip_cams = True
    run_teleop(yams_cfg, teleop_cfg)


if __name__ == "__main__":
    main()
