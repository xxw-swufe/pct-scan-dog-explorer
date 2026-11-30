#!/usr/bin/env bash
# Launch PCT + SCAN configured for zsibot-zsl_one (Livox MID-360).
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/_pct_scan_env.sh"

export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-nvidia}"
export QT_X11_NO_MITSHM="${QT_X11_NO_MITSHM:-1}"

exec ros2 launch pct_scan_bridge zsibot_mid360_pct_scan.launch.py "$@"
