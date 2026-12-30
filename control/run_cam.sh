#!/usr/bin/env bash
# Ego-view camera stream (RealSense D435 colour) on http://172.16.16.50:8081/stream.mjpg
# Lowest CPU priority so it cannot compete with the arms' real-time control.
HERE="$(cd "$(dirname "$0")" && pwd)"
exec nice -n 19 python3 -s "$HERE/camera.py"
