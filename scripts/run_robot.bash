#!/usr/bin/env bash
# Launch navigation stack in ROBOT mode (Real quadruped hardware)
# NOTE: Hardware output is DISABLED by default (enable_real_hardware:=false)
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    source /opt/ros/jazzy/setup.bash
elif [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
fi
source "${WS_DIR}/install/setup.bash"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

ENABLE_HW="${1:-false}"

echo "=========================================================="
echo "[RobotMode] Launching in ROBOT mode."
echo "[RobotMode] enable_real_hardware: ${ENABLE_HW}"
if [[ "${ENABLE_HW}" != "true" ]]; then
    echo "[RobotMode] SAFETY WARNING: Real hardware actuation is INHIBITED."
    echo "[RobotMode] Pass 'true' argument only after full pre-flight inspection."
fi
echo "=========================================================="

ros2 launch dog_hardware_bridge hardware_bridge.launch.py \
    mode:=robot \
    enable_real_hardware:="${ENABLE_HW}"
