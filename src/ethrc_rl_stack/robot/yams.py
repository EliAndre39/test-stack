from contextlib import suppress
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import signal
import subprocess
from typing import Any

import yaml
from lerobot.cameras.configs import Cv2Rotation
from lerobot.cameras.opencv import OpenCVCameraConfig

from lerobot_camera_cached import OpenCVCameraCachedConfig, RealSenseCameraCachedConfig
from lerobot_camera_zed.zed_config import ZEDCameraConfig
from lerobot_robot_yams import BiYamsFollower, BiYamsFollowerConfig, slow_move, split_arm_action
from lerobot_teleoperator_gello import BiYamsLeader, BiYamsLeaderConfig

logger = logging.getLogger(__name__)


def _default_yams_root() -> Path:
    return Path(__file__).resolve().parents[4] / "yams-robot-server"


@dataclass
class YamsConfig:
    root: Path = _default_yams_root()
    arms_config: Path = _default_yams_root() / "configs" / "arms.yaml"
    skip_cams: bool = False
    reset_can: bool = True
    set_usb_latency: bool = True
    free_server_ports: bool = True


@dataclass
class YamsSession:
    leader: BiYamsLeader
    follower: BiYamsFollower

    def align_to_leader(self, duration: float = 1.0) -> None:
        action = self.leader.get_action()
        slow_move(self.follower.left_arm, split_arm_action(action, "left_"), duration=duration)
        slow_move(self.follower.right_arm, split_arm_action(action, "right_"), duration=duration)

    def close(self) -> None:
        with suppress(Exception):
            self.follower.disconnect()
        with suppress(Exception):
            self.leader.disconnect()


def _free_port(port: int) -> None:
    result = subprocess.run(
        ["lsof", "-ti", f"tcp:{port}"],
        capture_output=True,
        text=True,
        check=False,
    )
    for pid in result.stdout.split():
        with suppress(ProcessLookupError):
            os.kill(int(pid), signal.SIGTERM)


def _set_usb_latency(port: str) -> None:
    device = Path(port).resolve().name
    latency_timer = Path("/sys/bus/usb-serial/devices") / device / "latency_timer"
    if latency_timer.exists():
        subprocess.run(
            ["sudo", "tee", str(latency_timer)],
            input="1\n",
            text=True,
            check=True,
        )


def _camera_configs(raw: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cameras = {}
    zed_id = None
    for name, raw_cfg in raw.items():
        cfg = dict(raw_cfg)
        camera_type = cfg.pop("type", "zed")
        if camera_type == "opencv":
            cameras[name] = OpenCVCameraConfig(**cfg)
            continue
        if camera_type == "opencv-cached":
            cameras[name] = OpenCVCameraCachedConfig(**cfg)
            continue
        if camera_type == "intelrealsense-cached":
            cameras[name] = RealSenseCameraCachedConfig(**cfg)
            continue
        if zed_id is None:
            from lerobot_camera_zed.zed_camera import ZEDCamera

            available = ZEDCamera.find_cameras()
            if not available:
                raise RuntimeError("No ZED camera found.")
            zed_id = available[0]["id"]
        if "rotation" in cfg and isinstance(cfg["rotation"], str):
            cfg["rotation"] = Cv2Rotation[cfg["rotation"]]
        cameras[name] = ZEDCameraConfig(camera_id=zed_id, **cfg)
    return cameras


def connect_yams(cfg: YamsConfig) -> YamsSession:
    cfg.root = cfg.root.resolve()
    cfg.arms_config = cfg.arms_config.resolve()
    arms = yaml.safe_load(cfg.arms_config.read_text())
    follower_cfg = arms["follower"]
    leader_cfg = arms["leader"]

    if cfg.reset_can:
        reset_script = cfg.root / "third_party" / "i2rt" / "scripts" / "reset_all_can.sh"
        subprocess.run(["bash", str(reset_script)], check=True)

    if cfg.free_server_ports:
        _free_port(int(follower_cfg["left_arm"]["server_port"]))
        _free_port(int(follower_cfg["right_arm"]["server_port"]))

    if cfg.set_usb_latency:
        _set_usb_latency(leader_cfg["left_arm"]["port"])
        _set_usb_latency(leader_cfg["right_arm"]["port"])

    cameras = {}
    if not cfg.skip_cams:
        cameras = _camera_configs(arms.get("cameras", {}).get("configs", {}))

    leader = BiYamsLeader(
        BiYamsLeaderConfig(
            left_arm_port=leader_cfg["left_arm"]["port"],
            right_arm_port=leader_cfg["right_arm"]["port"],
        )
    )
    follower = BiYamsFollower(
        BiYamsFollowerConfig(
            left_arm_can_port=follower_cfg["left_arm"]["can_port"],
            left_arm_server_port=follower_cfg["left_arm"]["server_port"],
            right_arm_can_port=follower_cfg["right_arm"]["can_port"],
            right_arm_server_port=follower_cfg["right_arm"]["server_port"],
            cameras=cameras,
        )
    )
    leader.connect()
    follower.connect()
    logger.info("Connected YAMS leader and follower")
    return YamsSession(leader=leader, follower=follower)
