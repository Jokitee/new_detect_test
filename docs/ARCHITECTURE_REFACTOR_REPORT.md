# `cpp_deploy` 框架重构优化报告（SRP 节点化 + 统一零参构建）

## 1. 重构目标与核心改动总览

本次重构面向 **RoboMaster 实车现场快速调车** 与 **ROS2 生态平滑演进** 两大痛点，对 `cpp_deploy/` 进行了系统性分层与解耦：

| 优化项 | 重构前痛点 | 重构后方案 |
| :--- | :--- | :--- |
| **目录与职责分层** | `src/main.cpp` 与 `sp_aim/src/sp_ekf_test_main.cpp` 单文件高度耦合采集、检测、位姿、串口、可视化 | 严格划分为 **`assets/`（资产）+ `config/`（SRP 配置）+ `tools/`（基础设施）+ `ros/`（SRP 节点层）** |
| **构建入口统一** | 顶层 `xmake.lua` 与 `sp_aim/xmake.lua` 两套重复脚本；必须手工记 `--with_mvsdk`、`--opencv_dir` 等大量编译参数 | **彻底移除全部命令行 `option()` 传参**，合并为**唯一顶层 [xmake.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/xmake.lua)**，由 [build_config.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/build_config.lua) 的 `1 / 0` 开关一键切换传统版 / 车体估计版 |
| **配置文件 SRP 拆分** | 相机内参/外参、算法阈值、串口参数、编译选项混在一起 | 严格拆分为 3 个单一职责文件：[build_config.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/build_config.lua)（编译与调度）、[camera_config.yaml](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/camera_config.yaml)（摄像头）、[runtime_config.yaml](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/runtime_config.yaml)（算法与串口），全部采用 **1=开 / 0=关 + 江科大风格中文注释** |
| **系统调度与硬件治理** | 线程数、CPU 绑核、GPU 加速分散在各处或靠 CLI 传入 | 收口至 `tools::sched`（[sched.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/include/tools/sched.hpp) / [sched.cpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/src/sched.cpp)），由配置文件统一控制线程优化、CPU 限核与 GPU 开关 |
| **ROS 节点化与兼容** | 无节点抽象，难以迁移至 ROS2 | 全部核心模块按 SRP 封装为继承 `tools::node::INode` 的 6 个 `rm::ros` 节点 + 标准消息 [messages.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/messages.hpp)，并内置 [ros2_adapter.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/ros2_adapter.hpp)、[package.xml](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/package.xml) 与 [CMakeLists.txt](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/CMakeLists.txt) |
| **统一 Log / 诊断规范** | `warning` 与 `spdlog logger` 重叠并存，格式不统一 | 合并为唯一轻量 **`tools::log`**（[log.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/include/tools/log.hpp) / [log.cpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/src/log.cpp)），彻底移除 `spdlog`；统一英文 `ERROR/WARNING/INFO: <Object> + <Definition>` 并配套合订语录表 [WARNING_ERROR_REFERENCE.md](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/docs/WARNING_ERROR_REFERENCE.md) |

---

## 2. 新架构拓扑与节点数据流（SRP）

```mermaid
flowchart LR
    subgraph CFG["config/ (SRP 配置层)"]
        B["build_config.lua\n(编译/版本/调度 1/0开关)"]
        C["camera_config.yaml\n(曝光/分辨率/内外参)"]
        R["runtime_config.yaml\n(检测/M1/观测器/PID)"]
    end

    subgraph TOOLS["tools/ (基础设施层)"]
        W["WarningLogger\nWARNING: Obj + Err"]
        S["SystemScheduler\n线程优化/限核/GPU"]
        L["ConfigLoader\n零依赖配置加载"]
    end

    subgraph ROS["ros/ (类 ROS / ROS2 兼容节点层)"]
        N1["CameraNode\n图像采集+降采样+去畸变"]
        CH(("LatestTopicChannel\n/rm_vision/image_frame"))
        N2["DetectorNode\nIFL-Net 2D检测"]
        N3["PoseNode\nPure-M1 6DoF位姿"]
        N4["ObserverNode\nSP25 EKF / G5 IMM-UKF\n(ENABLE_VEHICLE_OBSERVER=1)"]
        N5["ControlNode\n直瞄/闭环50Hz PID串口"]
        N6["VisualizerNode\nHUD显示与录屏"]
        RB["Ros2Bridge\n/rm_vision/aim_command"]
    end

    B --> S
    C --> L --> N1
    R --> L --> N2
    N1 --> CH
    CH -->|"传统模式 (=0)"| N2 --> N3 --> N5
    CH -->|"车体估计模式 (=1)"| N4 --> N5
    N5 --> N6
    N5 --> RB
    N1 -.-> W
    N4 -.-> W
    N5 -.-> W
```

### 2.1 大文件拆解与 `observer/` 彻底扁平化解耦

彻底消除了旧架构 `observer/sp_port/tools/` 的“工具层套娃”以及死代码残留（删除无引用 `exiter`、`recorder`、`thread_safe_queue`、`voter`）：
* **唯一顶层 `tools/`（零 `sp/` 嵌套）**：`tools/include/tools/` 与 `tools/src/` 扁平放置所有工具（`log`、`sched`、`config`、`node`、`math_tools`、`trajectory`、`img_tools`、`plotter`），彻底消除 `tools/src/sp/`、`rm_tools/`、`spdlog` 及 `logger` 与 `warning` 的重叠。
* **完全扁平化 `observer/`（零 `sp_new/` / `sp_port/`）**：拆解为 `observer/include/observer/` + `ekf/`、`imm/`、`tracker/`、`aim/`、`planner/` 5 个平级编译对象目录。

| 模块 / 原文件 | 拆分前 | 拆分后 |
| :--- | :---: | :--- |
| `src/sparse_edge_pose.cpp` | `1792 行` | 拆分为 `src/pose/` 下 6 个文件（`137~465 行`） |
| `src/main.cpp` | `1368 行` | 删除旧巨石入口，由 `ros/` 下 6 个 SRP 节点 + `rm_vision_main.cpp`(261) 取代 |
| `sp_aim/sp_port/tools/` | 嵌套工具层 + 死代码 | 抽离至顶层 `tools/`；删除 0 引用的 `exiter/recorder/voter/thread_safe_queue` |
| `imm_ukf_observer.cpp` | `895 行` | 拆分为 `observer/imm/` 下 4 个文件，由 `ENABLE_G5_IMM_UKF` 控编 |
| `pure_m1_bridge.cpp` | `584 行` | 拆分为 `observer/tracker/` 下 `pure_m1_color.cpp`(276) + `pure_m1_bridge.cpp`(327) |
| `src/ttl_serial.cpp` | `536 行` | 拆分为 `src/ttl_serial.cpp`(320) + `src/ttl_pid.cpp`(225) |
| `tools/src/config_loader.cpp` | `455 行` | 拆分为 `yaml_parser.cpp`(131) + `camera_config.cpp`(79) + `runtime_config.cpp`(197) |
| `xmake.lua` | `438 行` | 依赖探测抽至 `tools/xmake/deps.lua`，主 `xmake.lua` 按配置精准选择编译对象 |

### 2.2 各 SRP 节点单一职责对照表

| 节点 | 文件路径 | 单一职责（SRP） | 输入 / 输出消息 |
| :--- | :--- | :--- | :--- |
| **CameraNode** | [camera_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/camera_node.hpp) | 仅负责硬件/视频/图片采集、等比降采样、动态内参缩放与去畸变 | `Hardware` $\to$ `ImageFrameMsg` |
| **DetectorNode** | [detector_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/detector_node.hpp) | 仅负责 IFL-Net V2-Slim ONNX 目标检测推理 | `ImageFrameMsg` $\to$ `DetectionArrayMsg` |
| **PoseNode** | [pose_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/pose_node.hpp) | 仅负责 Pure-M1 6DoF 稀疏边缘解算、几何门控、短时先验与多目标并发 | `ImageFrameMsg + DetectionArrayMsg` $\to$ `PoseArrayMsg` |
| **ObserverNode** | [observer_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/observer_node.hpp) | 仅负责整车状态估计（SP25 EKF / G5 IMM-UKF）、Layer-2 先验闭环与弹道/TinyMPC 规划 | `ImageFrameMsg + GimbalFeedback` $\to$ `AimCommandMsg` |
| **ControlNode** | [control_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/control_node.hpp) | 仅负责传统直瞄外参补偿、50Hz PID TTL 串口发包与云台 RX 时间同步 | `PoseArrayMsg / AimCommandMsg` $\to$ `UART TX` |
| **VisualizerNode** | [visualizer_node.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/ros/include/rm_ros/visualizer_node.hpp) | 仅负责 HUD 渲染、安全无头窗口检测与 VideoWriter 录屏 | `Canvas + Status` $\to$ `Window / Video` |

---

## 3. 现场调车零参数使用指南

### 3.1 通过 Config 精准选择编译对象（1=编入，0=彻底跳过编译）
编辑 [config/build_config.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/build_config.lua)：
```lua
ENABLE_VEHICLE_OBSERVER     = 1,   -- 0仅编译传统无车体版，1编入observer对象
ENABLE_G5_IMM_UKF           = 1,   -- 0不编译observer/imm/，1编入G5 IMM-UKF
ENABLE_TINYMPC_PLANNER      = 0,   -- 0不编译observer/planner/与tinympc，1编入
ENABLE_UDP_PLOTTER          = 0,   -- 0不编译tools/src/sp/plotter.cpp，1编入
ENABLE_ROS2_BRIDGE          = 0,   -- 0本地节点，1编入rclcpp桥接
ENABLE_IMM_BENCH_TARGET     = 0,   -- 0不编译离线基准目标，1编入
```

### 3.2 调节系统调度优化（线程 / 限核 / GPU）
同样在 [config/build_config.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/build_config.lua)（编译默认值）或 [config/runtime_config.yaml](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/config/runtime_config.yaml)（运行时热改）：
```yaml
enable_thread_opt: 1       # 1=开启异步采集线程+多目标并发+高优先级控制, 0=关闭
enable_cpu_core_limit: 1   # 1=开启 sched_setaffinity 绑核与线程池限核, 0=不限制
max_cpu_cores: 4           # 最大使用核心数（树莓派5建议3~4, NUC建议4~6）
enable_gpu_accel: 1        # 1=开启硬件GPU自动择优加速, 0=纯CPU
enable_gpu_force: 0        # 0=自动对比择优, 1=强制锁定GPU
```

### 3.3 编译与启动（彻底零命令行参数）
```bash
cd cpp_deploy
xmake          # 自动读取 config/build_config.lua
xmake run      # 自动读取 config/camera_config.yaml + config/runtime_config.yaml
```
如需接入 ROS2 workspace：
```bash
# 将 cpp_deploy/ros 作为 ROS2 包放入 src/，或启用 build_config.lua 中 ENABLE_ROS2_BRIDGE = 1
colcon build --packages-select rm_vision_nodes
ros2 run rm_vision_nodes rm_vision_node
```

---

## 4. 兼容性与静态验证结果

* **本地未提交改动保护**：原有 `include/tav_pose/mv_camera.hpp` 与 `src/mv_camera.cpp` 中的 `sw_center_crop_` 修改完整保留、零冲突。
* **旧入口清理与目录统一**：已将 `sp_aim/` 重命名为 `observer/`，并清除旧巨石文件 `src/main.cpp`、`sp_aim/src/sp_ekf_test_main.cpp`、`sp_aim/xmake.lua` 与 `sp_aim/configs/`；所有配置与新建代码注释已精简为江科大清爽风格（移除冗长括号说明）。
* **静态审计通过项**（注：当前 Windows 工作区无 Linux GCC/xmake 工具链，已通过自动化脚本完成全仓 **93 个文件**的静态校验，需在 Linux 工控机执行最终 `xmake` 联编）：
  1. 全仓 `sp` / `sp_new` / `sp_port` / `rm_tools` 冗余子目录：**0**；`spdlog` 与旧 `logger` 残留：**0**。
  2. 93 个 C++/Lua 文件按 `xmake.lua` 精确 `-I` 路径校验本地 `#include`：**0 缺失**；括号配对：**0 异常**。
  3. 全部 **23 条 ERROR + 39 条 WARNING + 3 条 INFO** 均严格统一在 `tools::log` 下，并已 100% 同步登记至合订手册 [WARNING_ERROR_REFERENCE.md](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/docs/WARNING_ERROR_REFERENCE.md)。

