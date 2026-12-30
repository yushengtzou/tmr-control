# tmr-control

Mobile FR3 Duo 機器人上的電腦（Jetson，`~/tmr_ui/`）要放的程式：控制介面、手臂與底盤的啟動腳本、IK、相機、光達、Spine、Quest 遙操。

模擬、訓練、研究用的程式不在這裡。

## 啟動

每次開機後，先在兩支手臂的 Desk 做：離開 SafetyRecovery → Unlock joints → Activate FCI；底盤兩個輪子切到 Drive。然後：

    sudo nvpmodel -m 0 && sudo jetson_clocks   # 每次 Jetson 重開機都要做，否則手臂通訊會中斷
    ~/tmr_ui/start_all.sh          # 底盤 + 兩支手臂 + 介面 + 相機 + 光達
    ~/tmr_ui/stop_all.sh           # 全部停止

介面在 port 8080。各部分在自己的 screen：`screen -r tmr_right`（Ctrl-A D 離開）。

## 內容

| 路徑 | 用途 |
| --- | --- |
| `start_all.sh`、`stop_all.sh` | 啟動／停止全部 |
| `control/server.py` | 介面伺服器；所有速度與距離限制在這裡 |
| `control/run_*.sh`、`control/config/` | 各部分的啟動指令、ROS 控制器設定 |
| `control/ik/` | 笛卡兒點動與遙操用的 IK、機器人 URDF |
| `control/spine.py` | Spine REST API |
| `control/camera.py`、`cameras.json` | RealSense 串流與深度點雲（port 8081） |
| `control/lidar.py` | 兩顆 SICK nanoScan3（port 8082，只供顯示，不是安全功能） |
| `control/scene.py` | 3D 檢視 |
| `control/teleop.py`、`quest_relay_bridge.py`、`quest_open.sh`、`web/quest.html` | Quest 3 遙操 |
| `control/web/` | 網頁 |
| `control/tools/recover.cpp` | 手臂錯誤恢復，在機器人上編譯 |

## 不在版本庫裡，留在機器人上

- `control/poses.json`、`control/poses.real.json`：存下來的姿勢
- `control/certs/`：Quest 用的自簽憑證
- `control/tools/recover`：編譯出來的執行檔

## 環境

ROS 2 Humble、`~/ros2_ws`（Franka 的 bringup 與 `franka_mobile_sensors`）、Pinocchio、pyrealsense2。

「停止」鍵與逾時停止是軟體功能，不是安全功能。實體急停與無線急停要隨時在手邊。
