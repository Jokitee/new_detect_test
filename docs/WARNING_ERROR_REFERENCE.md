# 统一诊断手册：Warning / Error / Info 英文提示语录表

> **统一格式规范**（由 [log.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/include/tools/log.hpp) 与 [log.cpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/src/log.cpp) 统一输出，命名空间 `tools::log`，已彻底去除 `spdlog` 与重复 `logger`）：
> ```text
> ERROR:   <Object> + <Error Definition>   # 致命错误，通常导致编译失败、初始化中止或进程退出
> WARNING: <Object> + <Error Definition>   # 可恢复告警，系统自动降级、回退或跳过当前帧继续运行
> INFO:    <Object> + <Message>            # 关键启动与退出状态提示
> ```

---

## 一、ERROR 致命错误语录表（23 项）

### 1.1 `BuildSystem`（构建与依赖，[xmake.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/xmake.lua) / [deps.lua](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/xmake/deps.lua)）

| Error 完整语录 | 含义与触发条件 | 排查建议 |
| :--- | :--- | :--- |
| `ERROR: BuildSystem + Missing config/build_config.lua` | 缺少编译配置文件 | 确认在 `cpp_deploy/` 根目录执行 `xmake` |
| `ERROR: BuildSystem + Local OpenCV not found. Check config/build_config.lua.` | 未找到本机 OpenCV4 | 安装 `libopencv-dev`，或在 `build_config.lua` 填写 `CUSTOM_OPENCV_DIR` |
| `ERROR: BuildSystem + MindVision SDK not found for <arch>. Check config/build_config.lua.` | `ENABLE_MVSDK=1` 但未找到对应架构 SDK | 填写 `CUSTOM_MVSDK_DIR`，离线测试请将 `ENABLE_MVSDK` 置 `0` |
| `ERROR: BuildSystem + ROS2 environment not found while ENABLE_ROS2_BRIDGE=1.` | 开启 ROS2 桥接但未检测到 ROS2 环境 | 先 `source /opt/ros/<distro>/setup.bash`，或将 `ENABLE_ROS2_BRIDGE` 置 `0` |

### 1.2 `YamlLoader`（强校验 YAML 读取，[yaml.hpp](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/include/tools/yaml.hpp)）

| Error 完整语录 | 含义与触发条件 | 排查建议 |
| :--- | :--- | :--- |
| `ERROR: YamlLoader + Failed to load YAML file` | 无法打开目标 YAML 文件 | 检查路径与读权限 |
| `ERROR: YamlLoader + YAML syntax parse error` | YAML 语法格式错误 | 检查冒号后空格、缩进及数组括号配对 |
| `ERROR: YamlLoader + Required YAML key not found` | 缺少必需参数键名 | 查看后缀 detail 提示的键名并在配置中补齐 |

### 1.3 节点初始化致命错误（`CameraNode` / `DetectorNode` / `PoseNode` / `ObserverNode` / `Pipeline`）

| Error 完整语录 | 含义与触发条件 | 排查建议 |
| :--- | :--- | :--- |
| `ERROR: CameraNode + MindVision SDK disabled at build time (ENABLE_MVSDK=0)` | `input_mode=0` 但编译时关闭了相机 SDK | 在 `build_config.lua` 将 `ENABLE_MVSDK` 改为 `1` 重编 |
| `ERROR: CameraNode + Failed to open MindVision camera device` | 工业相机未连接、供电不足或被占用 | 检查 USB3.0 线缆、`lsusb` 及残留进程 |
| `ERROR: CameraNode + Failed to open offline video stream` | 视频文件路径无效或解码失败 | 检查 `camera_config.yaml` 中 `video_path` |
| `ERROR: CameraNode + Failed to load static input image` | 静态图片路径无效或损坏 | 检查 `camera_config.yaml` 中 `image_path` |
| `ERROR: CameraNode + Unsupported input_mode in camera_config.yaml` | `input_mode` 非 `0 / 1 / 2` | 仅支持 `0`相机、`1`视频、`2`单图 |
| `ERROR: DetectorNode + ONNX detection model file not found` | 找不到检测 ONNX 模型 | 检查 `assets/ifl_net_v2_448x336.onnx` |
| `ERROR: DetectorNode + Failed to initialize YoloDetector ONNX runtime` | OpenCV DNN 加载或 GPU 强制后端失败 | 若 `enable_gpu_force=1`，请改回 `0` |
| `ERROR: PoseNode + 3D character template CSV file not found` | 找不到模板文件 | 检查 `assets/templates.csv` |
| `ERROR: PoseNode + Loaded template CSV contains zero templates` | 模板文件为空 | 重新同步 `assets/templates.csv` |
| `ERROR: PoseNode + Failed to parse 3D template CSV` | 模板 CSV 字段格式异常 | 检查编码与逗号列数 |
| `ERROR: ObserverNode + Failed to generate merged compatibility YAML` | 无法写入 `logs/.merged_sp_runtime.yaml` | 检查 `logs/` 写权限 |
| `ERROR: ObserverNode + Failed to initialize vehicle observer pipeline` | 车体观测器/瞄准器初始化异常 | 按 detail 异常信息核对内外参维度与模型路径 |
| `ERROR: Pipeline + CameraNode initialization failed; aborting startup` | 采集节点启动失败，主程序退出 | 排查前一条 `CameraNode` ERROR |
| `ERROR: Pipeline + ObserverNode initialization failed; aborting startup` | 车体节点启动失败，主程序退出 | 排查前一条 `ObserverNode` ERROR |
| `ERROR: Pipeline + PoseNode initialization failed; aborting startup` | 位姿节点启动失败，主程序退出 | 排查前一条 `PoseNode` ERROR |
| `ERROR: Pipeline + DetectorNode initialization failed; aborting startup` | 检测节点启动失败，主程序退出 | 排查前一条 `DetectorNode` ERROR |

---

## 二、WARNING 可恢复告警语录表（39 项）

### 2.1 `ConfigLoader` & `SystemScheduler`（配置与系统调度，[tools/src/](file:///e:/27_HLJU_AimApp/RM_Vision_Think/cpp_deploy/tools/src/)）

| Warning 完整语录 | 触发原因与降级行为 | 排查建议 |
| :--- | :--- | :--- |
| `WARNING: ConfigLoader + Failed to open camera configuration file` | 找不到 `camera_config.yaml`，回退默认值 | 检查文件路径 |
| `WARNING: ConfigLoader + Failed to open runtime configuration file` | 找不到 `runtime_config.yaml`，回退默认值 | 检查文件路径 |
| `WARNING: ConfigLoader + Failed to write merged sp_port compatibility YAML` | 临时合并配置写入失败 | 检查 `logs/` 目录权限 |
| `WARNING: ConfigLoader + Invalid boolean/flag value in config` | 开关字段非法，回退默认值 | 统一使用 `1` 或 `0` |
| `WARNING: ConfigLoader + Invalid integer value in config` | 整型字段解析失败，回退默认值 | 检查整数格式 |
| `WARNING: ConfigLoader + Invalid floating-point value in config` | 浮点字段解析失败，回退默认值 | 检查小数格式 |
| `WARNING: ConfigLoader + Array length mismatch in config` | 矩阵/向量长度不符，保留默认值 | 核对内参 9 项、畸变 5 项、外参 9/3 项 |
| `WARNING: SystemScheduler + Invalid max_cpu_cores configuration` | `max_cpu_cores <= 0`，自动回退为 1 核 | 改为正整数 |
| `WARNING: SystemScheduler + Requested CPU core limit exceeds host cores` | 核数超过本机总数，自动钳位上限 | 按工控机实际核数调整 |
| `WARNING: SystemScheduler + Failed to apply process CPU affinity mask` | Linux 绑核调用被拒，继续普通调度 | 检查容器/cgroup 限制 |
| `WARNING: SystemScheduler + CPU affinity binding unsupported on non-Linux platform` | 非 Linux 平台提示 | 部署到 Linux 自动生效 |
| `WARNING: SystemScheduler + Failed to pin worker thread to CPU core` | 工作线程绑核失败 | 核对起始核心编号 |
| `WARNING: SystemScheduler + Real-time thread priority denied by OS permissions` | 无权限设置 `SCHED_RR`，降级为普通线程 | 如需实时优先级请用 `sudo` 或 `CAP_SYS_NICE` |

### 2.2 视觉与控制节点（`CameraNode` / `DetectorNode` / `PoseNode` / `ControlNode` / `VisualizerNode`）

| Warning 完整语录 | 触发原因与降级行为 | 排查建议 |
| :--- | :--- | :--- |
| `WARNING: CameraNode + Grab requested while node is not initialized` | 未初始化即抓图 | 检查启动流程 |
| `WARNING: CameraNode + Camera frame grab timeout` | 超过 `grab_timeout_ms` 无新帧（限频 2s） | 检查 USB 稳定性与曝光时长 |
| `WARNING: DetectorNode + Empty class name list; fallback to default armor classes` | 未提供类别表，回退默认类别 | 检查模板初始化顺序 |
| `WARNING: DetectorNode + Inference skipped because node is not initialized` | 未初始化跳过推理 | 检查启动日志 |
| `WARNING: DetectorNode + Empty input image received` | 收到空图跳过推理 | 检查上游抓图 |
| `WARNING: PoseNode + Corner prior ONNX missing; fallback to cold-start M1` | 缺 64×64 角点模型，自动降级纯冷启动 M1 | 补齐 `assets/roi_corner_v2_64x64.onnx` |
| `WARNING: PoseNode + Failed to load RoiCornerPrior; fallback to cold-start M1` | 角点网络加载失败，降级纯冷启动 M1 | 检查模型完整性或 GPU 开关 |
| `WARNING: PoseNode + Pose solve skipped because node is not initialized` | 未初始化跳过解算 | 检查启动日志 |
| `WARNING: PoseNode + Detection class ID out of template range` | 检测类别 ID 越界，跳过该框 | 核对检测模型与 `templates.csv` 类别一致性 |
| `WARNING: ControlNode + TTL serial auto-probe found no device; running in vision-only mode` | 自动探测未发现串口，纯视觉运行 | 检查 USB-CDC `/dev/ttyACM*` 连接与 `dialout` 组权限 |
| `WARNING: ControlNode + Failed to open configured TTL serial device; running in vision-only mode` | 指定串口打开失败，纯视觉运行 | 检查设备路径与权限 |
| `WARNING: ControlNode + Serial link lost; attempting reconnect` | USB 虚拟串口断开或板端重启，触发每秒自动重连 | 检查 USB 线稳定性 |
| `WARNING: ControlNode + Target depth behind muzzle plane in direct aim` | 直瞄外参补偿后目标深度 $\le 50\text{ mm}$ | 核对相机与枪口外参符号 |
| `WARNING: ControlNode + Non-finite direct aim angle computed` | 直瞄出现 `NaN`/`Inf`，丢弃本帧发包 | 检查位姿与外参数值 |
| `WARNING: VisualizerNode + No DISPLAY/WAYLAND_DISPLAY detected; auto-disabling GUI window` | 无桌面环境，自动关闭窗口防止崩溃 | SSH 无头模式建议把 `enable_window` 设 `0` |
| `WARNING: VisualizerNode + Failed to save output image` | 静图保存失败 | 检查输出路径权限 |
| `WARNING: VisualizerNode + Failed to open output VideoWriter` | 视频编码器打开失败，自动停止录屏 | 输出后缀建议使用 `.avi` |

### 2.3 车体估计与火控算法（`ObserverNode` / `Tracker` / `Target` / `Aimer` / `Planner`）

| Warning 完整语录 | 触发原因与降级行为 | 排查建议 |
| :--- | :--- | :--- |
| `WARNING: ObserverNode + Update skipped because node is not initialized` | 节点未初始化跳过更新 | 检查启动日志 |
| `WARNING: ObserverNode + Non-finite observer aim command computed` | 弹道输出 `NaN`/`Inf`，跳过发包 | 检查弹速与 IMU 反馈 |
| `WARNING: Tracker + Large frame dt detected; resetting tracker to lost` | 帧间隔异常过大，状态机安全复位为 `lost` | 检查相机掉帧或系统卡顿 |
| `WARNING: Tracker + Target observer diverged; resetting state` | 滤波器发散，自动重置目标 | 检查 PnP 误检门控参数 |
| `WARNING: Tracker + Abnormal observer convergence detected` | 收敛质量异常，触发保护 | 检查外参与目标标定 |
| `WARNING: Target + Estimated radius out of valid physical bounds` | 半径估计超出 `[0.05, 0.50] m` | 确认 `m1_gate` 是否开启 |
| `WARNING: Aimer + Initial ballistic trajectory unsolvable` | 初始弹道不可解，本帧不控枪 | 检查目标距离与 `bullet_speed` |
| `WARNING: Aimer + Iterative ballistic trajectory unsolvable` | 迭代预测后弹道不可解 | 同上 |
| `WARNING: Aimer + Empty armor candidate list during aim point selection` | 候选装甲板列表为空 | 检查目标状态有效性 |
| `WARNING: Planner + Target trajectory unsolvable in TinyMPC` | TinyMPC 弹道不可解，退回不控枪 | 检查弹速与规划约束 |

---

## 三、INFO 运行提示语录表（4 项）

| Info 完整语录 | 触发时机 |
| :--- | :--- |
| `INFO: ControlNode + Connected USB-CDC/TTL serial device=<path>` | 启动或断线重连后成功打开串口 |
| `INFO: Aimer + Loaded shoot mode offsets` | 成功加载可选多射击模式偏置 |
| `INFO: PureM1Bridge + model=<path> det=<backend> corner=<tag>` | Pure-M1 桥接器初始化完成并打印当前推理后端 |
| `INFO: Pipeline + Shutdown cleanly \| warnings=<N> errors=<M>` | 主程序优雅退出并汇总本次运行累计告警与错误数 |

