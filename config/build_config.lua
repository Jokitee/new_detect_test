--[[
================================================================================
  文件名：build_config.lua
  功  能：编译对象选择与系统调度总控配置
  说  明：1 为开启编译，0 为关闭，修改后直接执行 xmake
================================================================================
]]

return {

    -- ==================== 一、编译对象选择 ====================
    -- 车体估计器总开关，0仅编译传统版，1编译车体估计与火控对象
    ENABLE_VEHICLE_OBSERVER     = 1,

    -- 编译对象：自研 G5 IMM-UKF 内核，0不编入仅留SP25 EKF，1编入G5
    ENABLE_G5_IMM_UKF           = 1,

    -- 编译对象：TinyMPC 轨迹规划器，0不编译，1编入规划器与tinympc
    ENABLE_TINYMPC_PLANNER      = 0,

    -- 编译对象：UDP 波形调试输出，0不编译plotter，1编入
    ENABLE_UDP_PLOTTER          = 0,

    -- 编译对象：ROS2 原生话题桥接，0本地节点，1链接rclcpp
    ENABLE_ROS2_BRIDGE          = 0,

    -- 编译对象：G5 IMM-UKF 离线纯数学基准目标
    ENABLE_IMM_BENCH_TARGET     = 0,


    -- ==================== 二、系统调度与硬件加速 ====================
    -- 线程调度优化，1开启异步采集与并发解算，0关闭
    ENABLE_THREAD_OPT           = 1,

    -- 限制 CPU 核心数量，1开启绑核与线程池限核，0默认调用全部核心
    ENABLE_CPU_CORE_LIMIT       = 0,

    -- 最大允许使用的 CPU 核心数，0为全部逻辑核心
    MAX_CPU_CORES               = 0,

    -- 绑核起始逻辑核心号
    CPU_CORE_START_INDEX        = 0,

    -- GPU 硬件加速，0纯CPU，1启用GPU自动择优
    ENABLE_GPU_ACCEL            = 1,

    -- 强制锁定 GPU，0自动择优，1强制走GPU
    ENABLE_GPU_FORCE            = 0,


    -- ==================== 三、编译与 SDK 依赖 ====================
    -- 编译模式，0Debug，1Release
    ENABLE_RELEASE_MODE         = 1,

    -- 迈德威视工业相机 SDK，0离线测试，1实车相机
    ENABLE_MVSDK                = 1,

    -- 在线拉取 OpenCV，0使用本机库，1通过xrepo下载
    ENABLE_OPENCV_XREPO         = 0,

    -- 自定义库路径，留空自动探测
    CUSTOM_OPENCV_DIR           = "",
    CUSTOM_MVSDK_DIR            = "",


    -- ==================== 四、显示与告警日志 ====================
    -- 桌面窗口显示，0无头模式，1开启窗口
    ENABLE_VISUALIZER_WINDOW    = 1,

    -- 统一英文 Warning 输出开关
    ENABLE_WARNING_LOG          = 1,

}
