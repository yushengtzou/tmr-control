#!/usr/bin/env bash
# Starts the web UI on http://172.16.16.50:8080
HERE="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
exec python3 -s "$HERE/server.py"   # -s: system NumPy, needed by Pinocchio (IK)
