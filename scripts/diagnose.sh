#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-configs/teleop.yaml}
DURATION_S=${DURATION_S:-60}
STRICT=${STRICT:-0}
SKIP_CAMS=${SKIP_CAMS:-0}

LEADER_HZ=${LEADER_HZ:-}
JOINT_HZ=${JOINT_HZ:-}
CONTROL_HZ=${CONTROL_HZ:-}
CAMERA_HZ=${CAMERA_HZ:-}
LAG_TOL_MS=${LAG_TOL_MS:-}

cmd=(uv run ethrc-diagnose --config "$CONFIG" --duration-s "$DURATION_S")

if [[ "$STRICT" == "1" ]]; then
    cmd+=(--strict)
fi
if [[ "$SKIP_CAMS" == "1" ]]; then
    cmd+=(--skip-cams)
fi
if [[ -n "$LEADER_HZ" ]]; then
    cmd+=(--leader-hz "$LEADER_HZ")
fi
if [[ -n "$JOINT_HZ" ]]; then
    cmd+=(--joint-hz "$JOINT_HZ")
fi
if [[ -n "$CONTROL_HZ" ]]; then
    cmd+=(--control-hz "$CONTROL_HZ")
fi
if [[ -n "$CAMERA_HZ" ]]; then
    cmd+=(--camera-hz "$CAMERA_HZ")
fi
if [[ -n "$LAG_TOL_MS" ]]; then
    cmd+=(--lag-tolerance-ms "$LAG_TOL_MS")
fi

echo "Running diagnostics with:"
echo "  CONFIG=$CONFIG DURATION_S=$DURATION_S STRICT=$STRICT SKIP_CAMS=$SKIP_CAMS"
echo "  LEADER_HZ=${LEADER_HZ:-default} JOINT_HZ=${JOINT_HZ:-default} CONTROL_HZ=${CONTROL_HZ:-default} CAMERA_HZ=${CAMERA_HZ:-default}"
echo "  LAG_TOL_MS=${LAG_TOL_MS:-default}"
set -x
"${cmd[@]}"
set +x
