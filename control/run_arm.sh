#!/usr/bin/env bash
# Usage: run_arm.sh left|right [--sim]
# Starts one FR3v2 arm with Franka's franka.launch.py and loads the UI controllers INACTIVE.
set -e
ARM="$1"; SIM="$2"
case "$ARM" in
  right) IP=172.16.16.11 ;;
  left)  IP=172.16.16.12 ;;
  *) echo "usage: $0 left|right [--sim]"; exit 1 ;;
esac
HERE="$(cd "$(dirname "$0")" && pwd)"
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
BRINGUP=$(ros2 pkg prefix franka_bringup)/share/franka_bringup
GEN="$HERE/config/generated_controllers.yaml"
cat "$BRINGUP/config/controllers.yaml" "$HERE/config/ui_controllers_extra.yaml" > "$GEN"
FAKE=false; CTRL=ui_arm_controller
if [ "$SIM" = "--sim" ]; then FAKE=true; CTRL=ui_arm_controller_sim; fi

(
  # wait for the controller manager, then load the UI controllers inactive
  for i in $(seq 1 60); do
    ros2 service list 2>/dev/null | grep -q "^/$ARM/controller_manager/list_controllers$" && break
    sleep 1
  done
  ros2 run controller_manager spawner "$CTRL" -c "/$ARM/controller_manager" --inactive
  ros2 run controller_manager spawner gravity_compensation_example_controller -c "/$ARM/controller_manager" --inactive
  echo "[run_arm] $ARM: $CTRL and gravity_compensation loaded (inactive)"
  if [ "$SIM" != "--sim" ]; then
    # Not needed on the real robot (the UI reads measured_joint_states directly) and it burns
    # most of a CPU core re-publishing 1 kHz joint states in Python.
    pkill -f "joint_state_publisher.*__ns:=/$ARM" && echo "[run_arm] $ARM: stopped joint_state_publisher"
  fi
) &

exec ros2 launch franka_bringup franka.launch.py \
  robot_type:=fr3v2 robot_ip:=$IP namespace:=$ARM \
  load_gripper:=false use_fake_hardware:=$FAKE fake_sensor_commands:=false \
  controllers_yaml:="$GEN"
