#!/usr/bin/env bash
# Launch navigation stack in REPLAY mode (Read-only, no active motor output)
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    source /opt/ros/jazzy/setup.bash
elif [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
fi
source "${WS_DIR}/install/setup.bash"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

echo "[ReplayMode] Launching Hardware Safety Bridge in REPLAY mode..."
echo "[ReplayMode] Actuation outputs are STRICTLY disabled."
ros2 launch dog_hardware_bridge hardware_bridge.launch.py mode:=replay
