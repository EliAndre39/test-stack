# ETHRC RL Stack

`ethrc-rl-stack` is the runtime repo that sits above `../yams-robot-server`.

It owns:
- teleop loop
- inference loop
- DAgger loop
- training framework
- policy framework

The first concrete policy is `FlowMatchingPolicy`:
- conditional flow matching over action chunks
- pretrained `ResNet18` encoders for image observations
- `forward`, `compute_loss`, `reset`, and `act` implemented against the shared `Policy` base

The boundary is:
- `yams-robot-server` owns robot, camera, and teleoperator adapters
- `ethrc-rl-stack` owns timing, orchestration, policies, logging, and training
- `lerobot` is kept as a data/checkpoint dependency, not the runtime owner

## Repo layout

The default setup assumes the two repos live side by side:

```bash
~/ETHRC/
  yams-robot-server/
  ethrc-rl-stack/
```

`ethrc-rl-stack` depends on `../yams-robot-server` as an editable local package,
so this sibling layout matters unless you also update `pyproject.toml`.

## Setup

### 1. Clone both repos

```bash
cd ~/ETHRC
git clone <yams-robot-server-url>
git clone <ethrc-rl-stack-url>
```

### 2. Initialize `yams-robot-server`

`ethrc-rl-stack` does not replace the hardware adapter repo. We still depend on
`yams-robot-server` for:
- robot adapters
- leader/follower interfaces
- camera adapters
- `i2rt`

Initialize the submodules first:

```bash
cd ~/ETHRC/yams-robot-server
git submodule update --init --recursive
```

If `third_party/i2rt` is private and HTTPS auth fails, switch that submodule to
SSH in your local git config and retry:

```bash
git config submodule.third_party/i2rt.url git@github.com:ETHRoboticsClub/i2rt.git
git submodule update --init --recursive
```

### 3. Install native robot/camera prerequisites

The runtime stack installs Python dependencies, but the hardware prerequisites
still come from `yams-robot-server`.

At minimum:
- follow the setup notes in `~/ETHRC/yams-robot-server/README.md`
- make sure CAN and USB devices are reachable
- make sure leader calibration files exist
- make sure camera IDs in `configs/arms.yaml` are correct

If you use the ZED camera, install the ZED SDK so `libsl_zed.so` is available
on the machine. If you do not want cameras yet, run teleop with `--skip-cams`.

### 4. Create the `ethrc-rl-stack` environment

From the runtime repo:

```bash
cd ~/ETHRC/ethrc-rl-stack
uv sync
```

This installs `ethrc-rl-stack` plus the sibling `../yams-robot-server` repo as
editable dependencies in the same environment.

### 5. Run teleop

```bash
cd ~/ETHRC/ethrc-rl-stack
uv run ethrc-teleop --config configs/teleop.yaml
```

Or skip cameras during bring-up:

```bash
uv run ethrc-teleop --config configs/teleop.yaml --skip-cams
```

### 6. Run hardware frequency diagnostics

`ethrc-rl-stack` now includes script wrappers in `scripts/` similar to
`yams-robot-server/scripts`:

```bash
./scripts/diagnose.sh
```

Common overrides:

```bash
DURATION_S=60 CAMERA_HZ=30 LAG_TOL_MS=2.0 ./scripts/diagnose.sh
SKIP_CAMS=1 DURATION_S=60 ./scripts/diagnose.sh
STRICT=1 DURATION_S=30 ./scripts/diagnose.sh
```

RealSense-focused two-pass check (with cameras, then arms-only):

```bash
./scripts/diagnose_realsense.sh
```

## What lives where

`yams-robot-server`:
- hardware adapters
- camera drivers
- leader/follower implementations
- setup scripts and calibration

`ethrc-rl-stack`:
- teleop loop
- inference loop
- DAgger loop
- training framework
- policy definitions
- logging and timing control

## Timing model

Each stream has its own frequency. The first teleop loop already splits:
- leader reads
- follower joint reads
- camera reads
- control writes
- save/log snapshots

Every worker loop tracks:
- target Hz
- achieved Hz
- deadline misses
- worst lag
- worst step time

When a loop cannot sustain its target frequency it is signaled immediately. In
`strict_timing=true` mode the run stops on the first miss beyond tolerance.
