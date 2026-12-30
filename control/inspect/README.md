# 機櫃巡檢（實機介面層）

`run_inspect.py` 讓機器人對伺服器機櫃做一次巡檢：到正面、定位、逐排拍 LED 與連接器並判讀、繞到背面做同樣的事，最後寫出報告。
規劃與判讀沿用 `sim/inspect/` 在模擬裡驗證過的程式；`robot_rig.py` 把它們接到控制伺服器。

**狀態：只在模擬後端驗證過，還沒有在實機上跑過。** 實機缺的東西見最下面。

## 怎麼接的

| 需要的 | 來源 |
| --- | --- |
| 關節角、Spine 高度、故障 | `GET /api/state`（`server.py`） |
| 底盤位置 | `GET /api/state` 的 `odom`（里程計） |
| 手臂動作 | `POST /api/traj`：整段軌跡交給伺服器播放；`POST /api/traj/beat`：心跳 |
| 底盤動作 | `POST /api/base`，每 50 ms 重送 |
| Spine | `POST /api/spine` |
| 腕部影像 | `GET /rgbd/<left|right>_wrist.npz`（`camera.py`，彩色＋深度） |

巡檢程式不直接發 ROS 指令。速度、關節限制、Spine 範圍都以伺服器回報的為準：

- 手臂軌跡送出前，伺服器檢查每一點的關節限制、速度（`TRAJ_MAX`，實機預設 0.30 rad/s，可用 `TMR_TRAJ_MAX` 改）、起點是否就是手臂現在的位置；不合格整段拒絕。
- 0.5 秒沒收到心跳，手臂煞車。巡檢程式當掉、斷線、被 Ctrl-C，機器人都會停。
- 手臂跟不上指令時，軌跡的時間會等它，兩支手臂一起等。
- 任何故障（反射、指令被拒、沒有里程計）都會讓巡檢停下並寫進報告，不會繼續。

這些是軟體停止，不是安全功能。**實體急停要有人拿著。**

## 在模擬後端跑（不需要機器人）

    TMR_SIM_SCENE=inspect TMR_SIM_VIEWER=0 control/run_sim.sh &        # 同一個 server.py，後面是 MuJoCo 的機櫃場景
    MUJOCO_GL=egl .venv/bin/python control/inspect/run_inspect.py --prepare --check-sim

- `TMR_SIM_INSPECT_SEED=<n>`：換一組機櫃位置誤差與注入的瑕疵。
- `--prepare`（只有模擬）：切到保持、開啟 Spine、把手臂移到收納姿勢。
- `--check-sim`（只有模擬）：和注入的瑕疵比對。
- `TMR_TRAJ_MAX=0.30`：用實機的手臂速度上限跑。

## 在實機上跑

前置（在控制台 http://<機器人>:8080）：

1. 兩支手臂切到「保持」，並前往姿勢「收納」；Spine 開啟；底盤輪子切到 Drive。
2. 機器人停在機櫃正前方。`--start X Y YAW_DEG` 是它在機櫃地圖座標裡的位置：機櫃原點在 x = 2.6 m、y = 0，伺服器正面朝 -x。預設 `0 0 0` 表示在正面 2.6 m 處、面向機櫃。
3. 機櫃正面、背面各貼一張 ArUco 標籤，位置與模擬相同（`sim/mjcf/server_rack.json` 的 `markers`）。
4. 有人拿著急停。

第一次請加 `--confirm`，每個動作前會停下來等你按 Enter：

    python3 control/inspect/run_inspect.py --start 0 0 0 --confirm

報告寫在 `control/inspect/reports/<時間>/report.json`，另存每支手臂最後一張標註影像。

## 上實機前還缺的

1. **腕部相機**：實機目前沒有。裝好兩台 D405 後，在 `control/cameras.json` 的 `left_wrist`、`right_wrist` 填序號、內參（`depth_K`）與手眼校正（`mount`：相機在 Franka Hand 座標裡的位置與姿態）。現在填的是模擬假設的安裝位置。D405 的深度單位要設成 1 mm，或填 `depth_scale_mm`。
2. **里程計**：`server.py` 訂閱 `TMR_ODOM_TOPIC`（預設 `/swerve_drive_controller/odom`，`nav_msgs/Odometry`）。這個名稱沒有在實機上確認過；沒有里程計時巡檢會拒絕開始。里程計的精度決定站位準不準，模擬裡是完美的。
3. **機櫃模型**：規劃用的機櫃尺寸、LED 與連接器位置來自 `sim/mjcf/server_rack.json` 與 `inspect_scene.xml`，是模擬的那一座。換成實際的機櫃要重建這兩個檔。
4. **判讀門檻**：LED 顏色與連接器突出量的門檻是對模擬影像調的，實機要用實拍影像重新確認。
5. **環境**：Jetson 上要有 PyTorch（CUDA）、MuJoCo、SciPy、OpenCV（含 aruco）。cuArms 在 Jetson 上的速度沒有量過；`--planner baseline` 不需要顯示卡，但它在模擬裡背面常規劃失敗。
6. **門**：規劃假設正面沒有門、背面的門固定開 90°。門的角度不同時手臂可能撞到（深度地圖 `--depth-map` 還沒有接到這個介面）。
7. **找機櫃**：`sim/inspect/find_map.py`（從遠處找機櫃、建圖繞障礙物）還沒有接到這個介面，目前要人把機器人停到機櫃前。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `run_inspect.py` | 執行入口與流程 |
| `robot_rig.py` | `RobotRig`：`rack_inspect.Rig` 的實機版，所有動作與影像走 HTTP |
| `reports/` | 每次執行的報告（不進版本庫） |

需要一起放到機器人上的：`sim/inspect/rack_inspect.py`、`cuarms.py`、`depth_map.py`、`lg_localise.py`，`sim/mujoco_backend.py`、`sim/build_server_rack.py`（只用到常數），以及模型 `sim/mjcf/inspect_scene.xml`、`server_rack.json` 和它引用的網格。清單在 `deploy/robot.rsync`。
