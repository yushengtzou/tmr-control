#!/usr/bin/env bash
for s in tmr_ui tmr_left tmr_right tmr_base tmr_cam tmr_lidar; do
  screen -S $s -X stuff $'\003' 2>/dev/null   # Ctrl-C so ROS shuts down cleanly
done
sleep 4
for s in tmr_ui tmr_left tmr_right tmr_base tmr_cam tmr_lidar; do screen -S $s -X quit 2>/dev/null; done
screen -ls
exit 0   # screen -ls returns 1 when nothing is left; that must not stop "stop_all.sh && start_all.sh"
