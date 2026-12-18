# RM_Vision_Deploy

基于 **IFL-Net V2-Slim + Pure-M1 稀疏边缘 6DoF 位姿解算** 与可选 **整车状态估计器（SP25 11 维 EKF / G5 IMM-UKF）** 的 RoboMaster 自瞄视觉部署框架。

采用 **SRP（单一职责原则）类 ROS 节点化架构** 与 **零命令行传参配置驱动构建**，一套 `xmake.lua` 覆盖传统无车体版与带车体估计版，适配 **树莓派 5（`aarch64`）** 与 **Intel NUC / 工控机（`x86_64`）**。

---

## 目录结构

```text
cpp_deploy/
├── xmake.lua                  # 唯一统一构建入口，零命令行参数
├── assets/                    # ONNX 模型与 64 点 3D 字符模板
│   ├── ifl_net_v2_448x336.onnx
│   ├── roi_corner_v2_64x64.onnx
│   ├── roi_corner_v2_48x48.onnx
│   ├── char3_det_416.onnx
│   └── templates.csv
├── config/                    # SRP 配置文件（1 开 / 0 关）
│   ├── build_config.lua       # 编译对象选择、SDK、线程优化、CPU 限核、GPU 开关
│   ├── camera_config.yaml     # 摄像头采集、10ms 曝光、分辨率、内外参标定
│   └── runtime_config.yaml    # 检测、Pure-M1、观测器、火控 PID、串口与显示参数
├── tools/                     # 全项目唯一工具层（命名空间 tools::log/sched/cfg/node）
│   ├── include/tools/         # log, sched, config, yaml_parser, node, math_tools, trajectory, img_tools, plotter, yaml
│   ├── src/                   # 平铺实现源码
│   └── xmake/deps.lua         # 第三方依赖自动探测
├── observer/                  # 扁平化车体估计与火控核心（按配置按需编译）
│   ├── ekf/                   # SP25 11 维 CV-EKF 内核
│   ├── imm/                   # 自研 G5 IMM-UKF 内核
│   ├── tracker/               # 整车跟踪与 Pure-M1 桥接
│   ├── aim/                   # 弹道瞄准与击发决策
│   ├── planner/               # 可选 TinyMPC 轨迹规划器
│   └── include/               # 模块头文件
├── ros/                       # 6 个 SRP 类 ROS 节点 + ROS2 colcon 兼容包
│   ├── include/rm_ros/        # messages, ros2_adapter, camera/detector/pose/observer/control/visualizer_node
│   ├── src/                   # 节点实现与统一主入口 rm_vision_main.cpp
│   ├── package.xml
│   └── CMakeLists.txt
├── include/tav_pose/ & src/   # 底层检测器、Pure-M1（src/pose/）、迈德威视相机、TTL 串口
└── docs/
    ├── WARNING_ERROR_REFERENCE.md     # 统一英文 ERROR / WARNING / INFO 语录排查手册
    └── ARCHITECTURE_REFACTOR_REPORT.md # 框架重构优化报告
```

---

## 快速编译与运行（零命令行传参）

### 1. 安装依赖

```bash
# 基础依赖（传统无车体版仅需以下包）
sudo apt update
sudo apt install -y build-essential git pkg-config cmake libopencv-dev

# 带车体估计器版本额外依赖（已移除 spdlog 依赖）
sudo apt install -y libeigen3-dev libfmt-dev libyaml-cpp-dev nlohmann-json3-dev
```

> 迈德威视相机：安装对应架构的 MindVision Linux SDK（树莓派 5 为 `arm64`，NUC 为 `x64`）并配置 `88-mvusb.rules`；若仅离线跑视频/图片，可将 `config/build_config.lua` 中的 `ENABLE_MVSDK` 置 `0`。

### 2. 修改配置开关

编辑 `config/build_config.lua`（`1` = 开启，`0` = 关闭）：

```lua
-- 编译对象选择
ENABLE_VEHICLE_OBSERVER = 1,   -- 0 传统无车体版，1 带车体估计版
ENABLE_G5_IMM_UKF       = 1,   -- 0 仅编 SP25 EKF，1 编入自研 G5 IMM-UKF
ENABLE_TINYMPC_PLANNER  = 0,   -- 1 编入 TinyMPC 规划器，0 不编译
ENABLE_UDP_PLOTTER      = 0,   -- 1 编入 UDP 波形调试器，0 不编译
ENABLE_ROS2_BRIDGE      = 0,   -- 1 链接 rclcpp 发布 ROS2 话题，0 本地节点

-- 系统调度与硬件加速
ENABLE_THREAD_OPT       = 1,   -- 线程调度优化（异步采集 + 多目标并发）
ENABLE_CPU_CORE_LIMIT   = 1,   -- 限制 CPU 核数（sched_setaffinity + 线程池限制）
MAX_CPU_CORES           = 4,   -- 最大使用核心数
ENABLE_GPU_ACCEL        = 1,   -- 0 纯 CPU，1 启用硬件 GPU 自动择优
ENABLE_GPU_FORCE        = 0,   -- 0 自动择优，1 强制走 GPU
```

### 3. 一键编译与启动

```bash
cd cpp_deploy
xmake -j$(nproc)
xmake run
```

* 摄像头曝光（默认 `10000.0 us` 即 10 ms）、分辨率、降采样与内外参标定在 `config/camera_config.yaml` 中修改；
* 检测阈值、Pure-M1 门控、观测器内核、PID 与串口参数在 `config/runtime_config.yaml` 中修改，无需重新编译。

---

## ROS2 兼容构建（可选）

框架内置标准 ROS2 包描述文件 `ros/package.xml` 与 `ros/CMakeLists.txt`，可直接接入 ROS2 工作空间：

```bash
colcon build --packages-select rm_vision_nodes
ros2 run rm_vision_nodes rm_vision_node
```

启用 `ENABLE_ROS2_BRIDGE = 1` 后，节点会自动向 `/rm_vision/aim_command` 发布 `geometry_msgs/msg/Vector3Stamped` 瞄准控制话题。

---

## USB 虚拟串口 / TTL 串口通信与外参约定

* **USB-CDC 虚拟串口适配**：默认 `serial_device: "auto"` 优先自动探测 `/dev/gimbal`、`/dev/ttyACM0..N`（USB-CDC 虚拟串口），再回退探测 `/dev/ttyUSB*` 与 `/dev/ttyAMA0`；支持离线视频/静态图联调、自动置高 `DTR/RTS` 流控位以及断线热插拔重连（未接串口时仍自动降级纯视觉运行）。
* **参数**：波特率默认 `115200 8N1`（USB 虚拟串口下自动生效）。
* **TX 发送格式**（50 Hz 闭环 PID）：`r <dyaw_deg> <dpitch_deg> #`（偏航左正右负，俯仰下正上负）。
* **RX 接收格式**（云台世界系姿态角）：`yaw  pitch *`。
* **外参标定**（FLU 坐标系，`+X` 前、`+Y` 左、`+Z` 上，配置位于 `config/camera_config.yaml`）：
  * `t_camera2gimbal`: `[0.124, 0.0, -0.084]` m
  * `t_muzzle2gimbal`: `[0.200, 0.0, -0.030]` m

---

## 诊断与文档

* 全部英文日志格式统一为 `ERROR / WARNING / INFO: <Object> + <Definition>`，详见 [docs/WARNING_ERROR_REFERENCE.md](docs/WARNING_ERROR_REFERENCE.md)。
* 架构设计、节点数据流与文件拆解对照见 [docs/ARCHITECTURE_REFACTOR_REPORT.md](docs/ARCHITECTURE_REFACTOR_REPORT.md)。
