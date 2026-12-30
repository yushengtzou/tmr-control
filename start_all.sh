#!/usr/bin/env bash
# Usage: start_all.sh [--sim]
# Starts each piece in its own detached screen session:
#   tmr_base (real only), tmr_right, tmr_left, tmr_ui
# Look at one with: screen -r tmr_right   (detach: Ctrl-A D)
# Stop everything:  ~/tmr_ui/stop_all.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
SIM="$1"
if [ "$SIM" != "--sim" ]; then
  screen -dmS tmr_base bash -lc 'source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; ros2 launch franka_bringup mobile_teleop.launch.py controller_names:="swerve_drive_controller"; exec bash'
fi
screen -dmS tmr_right bash -lc "$HERE/control/run_arm.sh right $SIM; exec bash"
screen -dmS tmr_left  bash -lc "$HERE/control/run_arm.sh left $SIM; exec bash"
screen -dmS tmr_ui    bash -lc "$HERE/control/run_ui.sh; exec bash"
screen -ls | grep -q "\.tmr_cam" || screen -dmS tmr_cam bash -lc "$HERE/control/run_cam.sh; exec bash"   # ego-view camera (port 8081)
if [ "$SIM" != "--sim" ]; then
  screen -ls | grep -q "\.tmr_lidar" || screen -dmS tmr_lidar bash -lc "$HERE/control/run_lidar.sh; exec bash"   # lidar drivers + view (port 8082)
fi
sleep 1; screen -ls
echo "UI: http://172.16.16.50:8080"
