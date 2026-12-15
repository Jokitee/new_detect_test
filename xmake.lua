--[[
================================================================================
  文件名：xmake.lua
  功  能：RM_Vision_Think 统一构建入口
  说  明：零命令行参数，通过 config/build_config.lua 精准选择编译对象
================================================================================
]]

set_project("rm_vision_deploy")
set_version("2.1.0")
set_languages("c++17")
set_warnings("all")

add_rules("mode.release", "mode.debug")
add_moduledirs("tools/xmake")

-- ==================== 主目标：按 build_config.lua 组合编译对象 ====================
target("rm_vision_node")
    set_kind("binary")
    set_default(true)
    set_rundir(os.scriptdir())

    -- 顶层唯一公共头文件：底层视觉 + 唯一 tools 层 + ros 节点层
    add_includedirs("include", "tools/include", "ros/include")

    -- 基础编译对象：tools 核心 + 底层检测/位姿/相机/串口 + 类 ROS 节点
    add_files(
        "tools/src/log.cpp",
        "tools/src/sched.cpp",
        "tools/src/yaml_parser.cpp",
        "tools/src/camera_config.cpp",
        "tools/src/runtime_config.cpp",
        "src/*.cpp",
        "src/pose/*.cpp",
        "ros/src/camera_node.cpp",
        "ros/src/detector_node.cpp",
        "ros/src/pose_node.cpp",
        "ros/src/control_node.cpp",
        "ros/src/visualizer_node.cpp",
        "ros/src/rm_vision_main.cpp"
    )

    if is_plat("linux") then
        add_syslinks("pthread", "dl")
        add_ldflags("-rdynamic")
    end

    on_load(function (target)
        import("lib.detect.find_package")
        import("deps")

        local root_dir = target:scriptdir()
        local obs_dir  = path.join(root_dir, "observer")
        local cfg      = deps.load_build_config(path.join(root_dir, "config", "build_config.lua"))

        if deps.flag_on(cfg.ENABLE_RELEASE_MODE) then
            target:set("optimize", "fastest")
            target:set("symbols", "hidden")
        else
            target:set("optimize", "none")
            target:set("symbols", "debug")
        end

        target:add("defines",
            "RM_CFG_ENABLE_VEHICLE_OBSERVER="  .. deps.flag_num(cfg.ENABLE_VEHICLE_OBSERVER),
            "RM_CFG_ENABLE_G5_IMM_UKF="        .. deps.flag_num(cfg.ENABLE_G5_IMM_UKF),
            "RM_CFG_ENABLE_TINYMPC_PLANNER="   .. deps.flag_num(cfg.ENABLE_TINYMPC_PLANNER),
            "RM_CFG_ENABLE_UDP_PLOTTER="       .. deps.flag_num(cfg.ENABLE_UDP_PLOTTER),
            "RM_CFG_ENABLE_ROS2_BRIDGE="       .. deps.flag_num(cfg.ENABLE_ROS2_BRIDGE),
            "RM_CFG_ENABLE_THREAD_OPT="        .. deps.flag_num(cfg.ENABLE_THREAD_OPT),
            "RM_CFG_ENABLE_CPU_CORE_LIMIT="    .. deps.flag_num(cfg.ENABLE_CPU_CORE_LIMIT),
            "RM_CFG_MAX_CPU_CORES="            .. tostring(cfg.MAX_CPU_CORES or 4),
            "RM_CFG_CPU_CORE_START_INDEX="     .. tostring(cfg.CPU_CORE_START_INDEX or 0),
            "RM_CFG_ENABLE_GPU_ACCEL="         .. deps.flag_num(cfg.ENABLE_GPU_ACCEL),
            "RM_CFG_ENABLE_GPU_FORCE="         .. deps.flag_num(cfg.ENABLE_GPU_FORCE),
            "RM_CFG_ENABLE_VISUALIZER_WINDOW=" .. deps.flag_num(cfg.ENABLE_VISUALIZER_WINDOW),
            "RM_CFG_ENABLE_WARNING_LOG="       .. deps.flag_num(cfg.ENABLE_WARNING_LOG),
            'RM_DEPLOY_ROOT_DIR="'             .. root_dir:gsub("\\", "/") .. '"',
            'SP_AIM_SOURCE_DIR="'              .. obs_dir:gsub("\\", "/") .. '"',
            'NEW_DETECT_ROOT_DIR="'            .. root_dir:gsub("\\", "/") .. '"'
        )

        if deps.flag_on(cfg.ENABLE_VEHICLE_OBSERVER) then
            target:add("includedirs",
                path.join(obs_dir, "include"),
                path.join(obs_dir, "ekf"),
                path.join(obs_dir, "planner")
            )
            target:add("files",
                path.join(root_dir, "tools", "src", "math_tools.cpp"),
                path.join(root_dir, "tools", "src", "trajectory.cpp"),
                path.join(root_dir, "tools", "src", "img_tools.cpp"),
                path.join(root_dir, "ros", "src", "observer_node.cpp"),
                path.join(obs_dir, "ekf", "*.cpp"),
                path.join(obs_dir, "tracker", "*.cpp"),
                path.join(obs_dir, "aim", "*.cpp")
            )
            if deps.flag_on(cfg.ENABLE_G5_IMM_UKF) then
                target:add("files",
                    path.join(obs_dir, "imm", "imm_ukf_math.cpp"),
                    path.join(obs_dir, "imm", "imm_ukf_mix.cpp"),
                    path.join(obs_dir, "imm", "imm_ukf_update.cpp")
                )
            end
            if deps.flag_on(cfg.ENABLE_TINYMPC_PLANNER) then
                target:add("files",
                    path.join(obs_dir, "planner", "planner.cpp"),
                    path.join(obs_dir, "planner", "tinympc", "*.cpp")
                )
            end
            if deps.flag_on(cfg.ENABLE_UDP_PLOTTER) then
                target:add("files", path.join(root_dir, "tools", "src", "plotter.cpp"))
            end
        end

        local arch = (target.arch and target:arch()) or os.arch() or ""
        local is_arm64 = (arch:find("arm64") ~= nil) or (arch:find("aarch64") ~= nil)
        deps.configure_opencv(find_package, target, cfg, is_arm64)
        deps.configure_mvsdk(target, cfg, is_arm64, arch)
        deps.configure_ros2(target, cfg)
        if deps.flag_on(cfg.ENABLE_VEHICLE_OBSERVER) then
            deps.configure_observer_pkgs(find_package, target)
        end
    end)

-- ==================== 可选目标：IMM-UKF 离线基准 ====================
target("imm_ukf_bench")
    set_kind("binary")
    set_default(false)
    add_includedirs("observer/include")
    add_files(
        "observer/imm/imm_ukf_math.cpp",
        "observer/imm/imm_ukf_mix.cpp",
        "observer/imm/imm_ukf_update.cpp",
        "observer/imm/imm_ukf_bench_main.cpp"
    )
    on_load(function (target)
        import("lib.detect.find_package")
        import("deps")

        local cfg = deps.load_build_config(path.join(target:scriptdir(), "config", "build_config.lua"))
        if not deps.flag_on(cfg.ENABLE_IMM_BENCH_TARGET) then
            target:set("enabled", false)
            return
        end
        deps.configure_observer_pkgs(find_package, target)
    end)
