# tmr-control

Mobile FR3 Duo 機器人上的電腦（Jetson，`~/tmr_ui/`）要放的程式：控制介面、手臂與底盤的啟動腳本、IK、相機、光達、Spine、Quest 遙操。

模擬、訓練、研究用的程式不在這裡；`sim/` 底下只放機櫃巡檢在機器人上會用到的那幾個檔案。

## 啟動

每次開機後，先在兩支手臂的 Desk 做：離開 SafetyRecovery → Unlock joints → Activate FCI；底盤兩個輪子切到 Drive。然後：

    sudo nvpmodel -m 0 && sudo jetson_clocks   # 每次 Jetson 重開機都要做，否則手臂通訊會中斷
    ~/tmr_ui/start_all.sh          # 底盤 + 兩支手臂 + 介面 + 相機 + 光達
    ~/tmr_ui/stop_all.sh           # 全部停止

介面在 port 8080。各部分在自己的 screen：`screen -r tmr_right`（Ctrl-A D 離開）。

## 架構

```
 操作者
┌──────────────────┐
│ 瀏覽器  :8080     │──HTTP──┐
│ Quest 3 :8443 WSS │──WSS───┤
└──────────────────┘        │
                             ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│ control/server.py  控制伺服器（速度、關節限制、兩臂距離、逾時停止都在這裡）               │
│                                                                                          │
│  GET  /api/state                   關節角、Spine、模式、故障、里程計                      │
│  POST /api/jog /cart /goto /servo  點動、笛卡兒、前往姿勢、末端伺服（遙操）               │
│  POST /api/traj  /api/traj/beat    整段雙臂軌跡 + 心跳（0.5 s 沒收到就煞車）              │
│  POST /api/base                    底盤速度（逾時自動停）                                 │
│  POST /api/spine                   Spine 升降                                            │
│  POST /api/stop /recover /mode                                                           │
│                                                                                          │
│  內部：25 Hz 手臂指令迴圈 → IK（control/ik/）→ 限制檢查 → 送單點軌跡                      │
└───────┬─────────────────────┬─────────────────────┬─────────────────────┬────────────────┘
        │ ROS 2               │ ROS 2               │ HTTPS REST          │ ROS 2
        ▼                     ▼                     ▼                     ▼
┌────────────────┐   ┌───────────────────┐   ┌──────────────┐   ┌──────────────────────┐
│ 左、右 FR3      │   │ 底盤 swerve       │   │ Spine        │   │ 里程計 topic          │
│ ui_arm_        │   │ /swerve_drive_    │   │ REST API     │   │ （名稱未在實機確認）  │
│ controller     │   │ controller/cmd_vel│   └──────────────┘   └──────────────────────┘
│ (JTC, libfranka)│  └───────────────────┘
└────────────────┘

┌───────────────────────────────────────────────┐   ┌─────────────────────────────────┐
│ control/camera.py  :8081（獨立程式，低優先權） │   │ control/lidar.py  :8082         │
│  /stream/<id>.mjpg  /snapshot  /cloud          │   │  兩顆 SICK nanoScan3，只供顯示   │
│  /rgbd/<id>.npz    彩色 + 原始深度             │   │  （不是安全功能）                │
│  相機：Spine D435、車身 4×D455、               │   └─────────────────────────────────┘
│        腕部 2×D405（尚未安裝）                 │
└───────────────────────────────────────────────┘

                ▲ HTTP（只透過上面兩個服務，不直接碰硬體）
                │
┌───────────────┴──────────────────────────────────────────────────────────────────────────┐
│ control/inspect/  機櫃巡檢（只在模擬後端驗證過，還沒有在實機上跑過）                      │
│                                                                                          │
│  run_inspect.py   到正面 → 定位 → 逐排拍照判讀 → 繞到背面 → 同樣流程 → 報告（JSON）       │
│  robot_rig.py     轉接層：讀狀態、送軌跡與心跳、送底盤速度、升降 Spine、取腕部影像        │
│        │                                                                                 │
│        ▼ 規劃與判讀（sim/inspect/）                                                      │
│  rack_inspect.py  站位、IK、拍照姿勢、LED／連接器判讀、ArUco 定位                        │
│  cuarms.py        雙臂規劃（roadmap、衝突表、LaCAM + PIBT，需要 GPU）                    │
│  MuJoCo           只當函式庫用：機器人與機櫃的模型，做碰撞檢查與 IK                      │
└──────────────────────────────────────────────────────────────────────────────────────────┘
```

- 所有動作都經過 `server.py`：巡檢程式不直接發 ROS 指令，速度上限、關節限制、逾時停止對它一樣有效。
- 軌跡靠心跳維持：巡檢程式當掉或斷線，0.5 秒內手臂煞車、底盤停下。
- 軟體停止不是安全功能。實體急停與無線急停是唯一的安全手段；光達目前只供顯示。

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
| `control/inspect/` | 機櫃巡檢：執行入口與接到伺服器的轉接層，見 [`control/inspect/README.md`](control/inspect/README.md) |
| `sim/inspect/`、`sim/mjcf/`、`sim/*.py` | 巡檢沿用的規劃與判讀程式，以及機器人的模型（規劃時做碰撞檢查與 IK） |

## 不在版本庫裡，留在機器人上

- `control/poses.json`、`control/poses.real.json`：存下來的姿勢
- `control/certs/`：Quest 用的自簽憑證
- `control/tools/recover`：編譯出來的執行檔
- `sim/mjcf/assets/server_rack/`：機櫃的網格與貼圖（來自第三方的場景檔，不公開）。巡檢要用，直接複製到機器人上；沒有它 `inspect_scene.xml` 載不起來
- `control/inspect/reports/`：巡檢報告

## 環境

ROS 2 Humble、`~/ros2_ws`（Franka 的 bringup 與 `franka_mobile_sensors`）、Pinocchio、pyrealsense2。

機櫃巡檢另外需要：PyTorch（CUDA）、MuJoCo、SciPy、OpenCV（含 aruco）。

「停止」鍵與逾時停止是軟體功能，不是安全功能。實體急停與無線急停要隨時在手邊。
