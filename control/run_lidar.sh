#!/bin/bash
# SICK scanner drivers (Franka's launch, lidars only) + the HTTP view used by the web page. Low priority.
source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash
HERE="$(cd "$(dirname "$0")" && pwd)"
nice -n 10 ros2 launch franka_mobile_sensors franka_mobile_sensors.launch.py start_cameras:=false start_rviz:=false start_lidars:=true &
trap 'kill %1 2>/dev/null' EXIT
exec nice -n 19 python3 -s "$HERE/lidar.py"
