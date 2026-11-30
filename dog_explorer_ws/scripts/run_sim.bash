#!/usr/bin/env bash
# Launch full M4 autonomous exploration in Gazebo simulation mode
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "${WS_DIR}/install/setup.bash"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

echo "[SimMode] Starting Gazebo Harmonic, Nav2, Frontier, and Vision Detection..."
ros2 launch dog_frontier_explorer exploration_demo.launch.py gui:=true rviz:=true vision:=true
