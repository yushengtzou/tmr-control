#!/usr/bin/env bash
# Open the teleop page in the Quest's browser over adb (no typing in the headset).
#   ./quest_open.sh          Wi-Fi: https://<this machine>:8443/quest   (Quest on the same network; cert warning once)
#   ./quest_open.sh --usb    USB:   adb reverse, then http://localhost:8080/quest  (no cert warning, no Wi-Fi needed;
#                                   localhost counts as a secure origin, so WebXR works over plain http)
# Needs: developer mode on the headset (Meta Horizon app), USB-C cable, "Allow USB debugging" accepted in the headset.
set -e
# -d everywhere: the USB device only (adb may also list unrelated "emulator-NNNN" entries)
PAGE=quest
UI_PORT="${TMR_UI_PORT:-8080}"
HTTPS_PORT="${TMR_UI_HTTPS_PORT:-8443}"

state=$(adb -d get-state 2>&1 || true)
if [ "$state" != "device" ]; then
  echo "Quest 沒有連上 adb：$state"
  adb devices -l
  echo "檢查：USB-C 線接好、頭盔已開發者模式、頭盔裡按了「允許 USB 偵錯」；"
  echo "      若顯示 no permissions，要先加 udev 規則（見 README）。"
  exit 1
fi

if [ "$1" = "--usb" ]; then
  adb -d reverse tcp:"$UI_PORT" tcp:"$UI_PORT" >/dev/null
  URL="http://localhost:$UI_PORT/$PAGE"
else
  IP=$(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p')
  URL="https://$IP:$HTTPS_PORT/$PAGE"
fi
adb -d shell am start -a android.intent.action.VIEW -d "$URL" com.oculus.browser >/dev/null
echo "已在頭盔裡開啟 $URL"
