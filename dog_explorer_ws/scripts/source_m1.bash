#!/usr/bin/env bash
# Source ROS 2 Jazzy and this workspace. OctoMap is the system Jazzy package.
source /opt/ros/jazzy/setup.bash
if [[ -f /home/w/dog_explorer_ws/install/setup.bash ]]; then
  source /home/w/dog_explorer_ws/install/setup.bash
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
