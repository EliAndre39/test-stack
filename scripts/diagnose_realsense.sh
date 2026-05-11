#!/usr/bin/env bash
set -euo pipefail

# Camera-focused diagnostics:
# 1) Full stack (arms + cameras)
# 2) Arms only (skip cams)
# Compare misses/lag between the two runs to isolate camera-side pressure.

CONFIG=${CONFIG:-configs/teleop.yaml}
DURATION_S=${DURATION_S:-60}
CAMERA_HZ=${CAMERA_HZ:-30}
LAG_TOL_MS=${LAG_TOL_MS:-2.0}

echo "=== Pass 1/2: full stack (with cameras) ==="
CAMERA_HZ="$CAMERA_HZ" LAG_TOL_MS="$LAG_TOL_MS" DURATION_S="$DURATION_S" CONFIG="$CONFIG" \
    ./scripts/diagnose.sh

echo
echo "=== Pass 2/2: arms only (skip cameras) ==="
SKIP_CAMS=1 LAG_TOL_MS="$LAG_TOL_MS" DURATION_S="$DURATION_S" CONFIG="$CONFIG" \
    ./scripts/diagnose.sh

echo
echo "Done. Compare control_hold and joints miss/lag between pass 1 and pass 2."
