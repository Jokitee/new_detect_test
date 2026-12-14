--[[
================================================================================
  文件名：xmake.lua
  功  能：RM_Vision_Think 统一构建入口
  说  明：零命令行参数，通过 config/build_config.lua 精准选择编译对象
================================================================================
]]

local root_dir = os.scriptdir()
local obs_dir  = path.join(root_dir, "observer")
local cfg_file = path.join(root_dir, "config", "build_config.lua")
local deps_mod = path.join(root_dir, "tools", "xmake", "deps.lua")

assert(os.isfile(cfg_file), "ERROR: BuildSystem + Missing config/build_config.lua")
local cfg  = dofile(cfg_file)
local deps = dofile(deps_mod)

local function flag_on(v)  return (v == 1 or v == true) end
local function flag_num(v) return flag_on(v) and 1 or 0 end

set_project("rm_vision_deploy")
set_version("2.1.0")
set_languages("c++17")
set_warnings("all")

if flag_on(cfg.ENABLE_RELEASE_MODE) then
    set_optimize("fastest")
    set_symbols("hidden")
else
    set_optimize("none")
    set_symbols("debug")
end

add_rules("mode.release", "mode.debug")

if flag_on(cfg.ENABLE_OPENCV_XREPO) then
    add_requires("opencv 4.13.x", {configs = {shared = true}})
end

-- ==================== 主目标：按 build_config.lua 组合编译对象 ====================
target("rm_vision_node")
    set_kind("binary")
    set_default(true)
    set_rundir(root_dir)

    add_defines(
        "RM_CFG_ENABLE_VEHICLE_OBSERVER="  .. flag_num(cfg.ENABLE_VEHICLE_OBSERVER),
        "RM_CFG_ENABLE_G5_IMM_UKF="        .. flag_num(cfg.ENABLE_G5_IMM_UKF),
        "RM_CFG_ENABLE_TINYMPC_PLANNER="   .. flag_num(cfg.ENABLE_TINYMPC_PLANNER),
        "RM_CFG_ENABLE_UDP_PLOTTER="       .. flag_num(cfg.ENABLE_UDP_PLOTTER),
        "RM_CFG_ENABLE_ROS2_BRIDGE="       .. flag_num(cfg.ENABLE_ROS2_BRIDGE),
        "RM_CFG_ENABLE_THREAD_OPT="        .. flag_num(cfg.ENABLE_THREAD_OPT),
        "RM_CFG_ENABLE_CPU_CORE_LIMIT="    .. flag_num(cfg.ENABLE_CPU_CORE_LIMIT),
        "RM_CFG_MAX_CPU_CORES="            .. tostring(cfg.MAX_CPU_CORES or 4),
        "RM_CFG_CPU_CORE_START_INDEX="     .. tostring(cfg.CPU_CORE_START_INDEX or 0),
        "RM_CFG_ENABLE_GPU_ACCEL="         .. flag_num(cfg.ENABLE_GPU_ACCEL),
        "RM_CFG_ENABLE_GPU_FORCE="         .. flag_num(cfg.ENABLE_GPU_FORCE),
        "RM_CFG_ENABLE_VISUALIZER_WINDOW=" .. flag_num(cfg.ENABLE_VISUALIZER_WINDOW),
        "RM_CFG_ENABLE_WARNING_LOG="       .. flag_num(cfg.ENABLE_WARNING_LOG),
        'RM_DEPLOY_ROOT_DIR="'             .. root_dir:gsub("\\", "/") .. '"',
        'SP_AIM_SOURCE_DIR="'              .. obs_dir:gsub("\\", "/") .. '"',
        'NEW_DETECT_ROOT_DIR="'            .. root_dir:gsub("\\", "/") .. '"'
    )

    -- 顶层唯一公共头文件：底层视觉 + 唯一 tools 层 + ros 节点层
    add_includedirs(
        path.join(root_dir, "include"),
        path.join(root_dir, "tools", "include"),
        path.join(root_dir, "ros", "include")
    )

    -- 基础编译对象：tools 核心 + 底层检测/位姿/相机/串口 + 类 ROS 节点
    add_files(
        path.join(root_dir, "tools", "src", "log.cpp"),
        path.join(root_dir, "tools", "src", "sched.cpp"),
        path.join(root_dir, "tools", "src", "yaml_parser.cpp"),
        path.join(root_dir, "tools", "src", "camera_config.cpp"),
        path.join(root_dir, "tools", "src", "runtime_config.cpp"),
        path.join(root_dir, "src", "*.cpp"),
        path.join(root_dir, "src", "pose", "*.cpp"),
        path.join(root_dir, "ros", "src", "camera_node.cpp"),
        path.join(root_dir, "ros", "src", "detector_node.cpp"),
        path.join(root_dir, "ros", "src", "pose_node.cpp"),
        path.join(root_dir, "ros", "src", "control_node.cpp"),
        path.join(root_dir, "ros", "src", "visualizer_node.cpp"),
        path.join(root_dir, "ros", "src", "rm_vision_main.cpp")
    )

    -- 按配置按需选编车体估计器相关对象
    if flag_on(cfg.ENABLE_VEHICLE_OBSERVER) then
        add_includedirs(
            path.join(obs_dir, "include"),
            path.join(obs_dir, "ekf"),
            path.join(obs_dir, "planner")
        )
        add_files(
            path.join(root_dir, "tools", "src", "math_tools.cpp"),
            path.join(root_dir, "tools", "src", "trajectory.cpp"),
            path.join(root_dir, "tools", "src", "img_tools.cpp"),
            path.join(root_dir, "ros", "src", "observer_node.cpp"),
            path.join(obs_dir, "ekf", "*.cpp"),
            path.join(obs_dir, "tracker", "*.cpp"),
            path.join(obs_dir, "aim", "*.cpp")
        )
        if flag_on(cfg.ENABLE_G5_IMM_UKF) then
            add_files(
                path.join(obs_dir, "imm", "imm_ukf_math.cpp"),
                path.join(obs_dir, "imm", "imm_ukf_mix.cpp"),
                path.join(obs_dir, "imm", "imm_ukf_update.cpp")
            )
        end
        if flag_on(cfg.ENABLE_TINYMPC_PLANNER) then
            add_files(
                path.join(obs_dir, "planner", "planner.cpp"),
                path.join(obs_dir, "planner", "tinympc", "*.cpp")
            )
        end
        if flag_on(cfg.ENABLE_UDP_PLOTTER) then
            add_files(path.join(root_dir, "tools", "src", "plotter.cpp"))
        end
    end

    if flag_on(cfg.ENABLE_OPENCV_XREPO) then
        add_packages("opencv")
    end

    on_load(function (target)
        import("lib.detect.find_package")
        local arch = (target.arch and target:arch()) or os.arch() or ""
        local is_arm64 = arch:find("arm64") or arch:find("aarch64")

        if not flag_on(cfg.ENABLE_OPENCV_XREPO) then
            deps.configure_opencv(find_package, target, cfg, is_arm64)
        end
        deps.configure_mvsdk(target, cfg, is_arm64, arch)
        deps.configure_ros2(target, cfg)
        if flag_on(cfg.ENABLE_VEHICLE_OBSERVER) then
            deps.configure_observer_pkgs(find_package, target)
        end
    end)

    if is_plat("linux") then
        add_syslinks("pthread", "dl")
        add_ldflags("-rdynamic")
    end

-- ==================== 可选目标：IMM-UKF 离线基准 ====================
if flag_on(cfg.ENABLE_IMM_BENCH_TARGET) then
    target("imm_ukf_bench")
        set_kind("binary")
        set_default(false)
        add_includedirs(path.join(obs_dir, "include"))
        add_files(
            path.join(obs_dir, "imm", "imm_ukf_math.cpp"),
            path.join(obs_dir, "imm", "imm_ukf_mix.cpp"),
            path.join(obs_dir, "imm", "imm_ukf_update.cpp"),
            path.join(obs_dir, "imm", "imm_ukf_bench_main.cpp")
        )
        on_load(function (target)
            import("lib.detect.find_package")
            deps.configure_observer_pkgs(find_package, target)
        end)
end
