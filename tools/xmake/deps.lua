--[[
================================================================================
  文件名：tools/xmake/deps.lua
  功  能：第三方库自动探测与构建配置加载模块（Xmake script-scope module）
================================================================================
]]

function flag_on(v)
    return (v == 1 or v == true)
end

function flag_num(v)
    return flag_on(v) and 1 or 0
end

function load_build_config(cfg_file)
    if not os.isfile(cfg_file) then
        raise("ERROR: BuildSystem + Missing config/build_config.lua")
    end
    local text = io.readfile(cfg_file)
    if not text then
        raise("ERROR: BuildSystem + Failed to read config/build_config.lua")
    end
    text = text:gsub("%-%-%[%[.-%]%]", "")
    local cfg = {}
    for line in text:gmatch("[^\r\n]+") do
        local clean = line:gsub("%-%-.*$", "")
        local k, v = clean:match("^%s*([%w_]+)%s*=%s*(.-)%s*,?%s*$")
        if k and v and #v > 0 then
            if v == "true" then
                cfg[k] = true
            elseif v == "false" then
                cfg[k] = false
            elseif tonumber(v) ~= nil then
                cfg[k] = tonumber(v)
            else
                local s = v:match('^"(.*)"$') or v:match("^'(.*)'$")
                cfg[k] = s or v
            end
        end
    end
    return cfg
end

local function expand_home(p)
    local home = os.getenv("HOME") or ""
    if #home > 0 and p:sub(1, 2) == "~/" then
        return path.join(home, p:sub(3))
    end
    return p
end

local function try_pkg(find_package, target, names, fallback_incs, fallback_links)
    for _, n in ipairs(names) do
        local pkg = find_package(n)
        if pkg then
            if pkg.includedirs then target:add("includedirs", pkg.includedirs) end
            if pkg.sysincludedirs then target:add("includedirs", pkg.sysincludedirs) end
            if pkg.defines then target:add("defines", pkg.defines) end
            if pkg.cxflags then target:add("cxflags", pkg.cxflags) end
            if pkg.cxxflags then target:add("cxxflags", pkg.cxxflags) end
            if pkg.linkdirs then
                target:add("linkdirs", pkg.linkdirs)
                target:add("rpathdirs", pkg.linkdirs)
            end
            if pkg.links then target:add("links", pkg.links) end
            return true
        end
    end
    for _, inc in ipairs(fallback_incs or {}) do
        if os.isdir(inc) then target:add("includedirs", inc) end
    end
    for _, l in ipairs(fallback_links or {}) do
        target:add("links", l)
    end
    return false
end

function configure_opencv(find_package, target, cfg, is_arm64)
    local function try_prefix(prefix)
        if not prefix or #prefix == 0 or not os.isdir(prefix) then return false end
        local incdir = nil
        for _, ci in ipairs({
            path.join(prefix, "include", "opencv4"),
            path.join(prefix, "include", "aarch64-linux-gnu", "opencv4"),
            path.join(prefix, "include", "x86_64-linux-gnu", "opencv4"),
            path.join(prefix, "include")
        }) do
            if os.isfile(path.join(ci, "opencv2", "opencv.hpp")) then
                incdir = ci
                break
            end
        end
        if not incdir then return false end

        local mods = {
            "opencv_dnn", "opencv_calib3d", "opencv_highgui", "opencv_videoio",
            "opencv_imgcodecs", "opencv_features2d", "opencv_flann",
            "opencv_imgproc", "opencv_core"
        }
        local lib_cands = is_arm64 and {
            path.join(prefix, "lib"), path.join(prefix, "lib", "aarch64-linux-gnu"),
            path.join(prefix, "lib64"), path.join(prefix, "lib", "x86_64-linux-gnu")
        } or {
            path.join(prefix, "lib"), path.join(prefix, "lib64"),
            path.join(prefix, "lib", "x86_64-linux-gnu"), path.join(prefix, "lib", "aarch64-linux-gnu")
        }
        for _, cl in ipairs(lib_cands) do
            if os.isdir(cl) then
                if os.isfile(path.join(cl, "libopencv_world.so")) or os.isfile(path.join(cl, "libopencv_world.a")) then
                    target:add("includedirs", incdir)
                    target:add("linkdirs", cl)
                    target:add("rpathdirs", cl)
                    target:add("links", "opencv_world")
                    return true
                end
                local found = {}
                for _, m in ipairs(mods) do
                    if os.isfile(path.join(cl, "lib" .. m .. ".so")) or os.isfile(path.join(cl, "lib" .. m .. ".a")) then
                        table.insert(found, m)
                    end
                end
                if #found > 0 then
                    target:add("includedirs", incdir)
                    target:add("linkdirs", cl)
                    target:add("rpathdirs", cl)
                    target:add("links", found)
                    return true
                end
            end
        end
        return false
    end

    local cands = {}
    local home = os.getenv("HOME") or ""
    if cfg.CUSTOM_OPENCV_DIR and #cfg.CUSTOM_OPENCV_DIR > 0 then
        table.insert(cands, expand_home(cfg.CUSTOM_OPENCV_DIR))
    end
    for _, evn in ipairs({"OpenCV_DIR", "OPENCV_DIR"}) do
        local ev = os.getenv(evn)
        if ev and #ev > 0 then
            table.insert(cands, ev)
            local p2 = path.directory(path.directory(ev))
            table.insert(cands, p2)
            table.insert(cands, path.directory(p2))
        end
    end
    if #home > 0 then
        table.insert(cands, path.join(home, "install"))
        table.insert(cands, path.join(home, "install", "opencv4"))
        table.insert(cands, path.join(home, "install", "opencv-4.13.0"))
        table.insert(cands, path.join(home, "opencv", "install"))
        table.insert(cands, path.join(home, "opencv-4.13.0", "install"))
    end
    table.insert(cands, "/usr/local")
    table.insert(cands, "/usr")
    for _, p in ipairs(cands) do
        if try_prefix(p) then return end
    end
    if try_pkg(find_package, target, {"pkgconfig::opencv4", "pkgconfig::opencv", "cmake::OpenCV"}, {}, {}) then
        return
    end
    raise("ERROR: BuildSystem + Local OpenCV not found. Check config/build_config.lua.")
end

function configure_mvsdk(target, cfg, is_arm64, arch)
    if not flag_on(cfg.ENABLE_MVSDK) then
        target:add("defines", "TAV_WITH_MVSDK=0")
        return
    end
    local roots = {}
    local home = os.getenv("HOME") or ""
    if cfg.CUSTOM_MVSDK_DIR and #cfg.CUSTOM_MVSDK_DIR > 0 then
        table.insert(roots, expand_home(cfg.CUSTOM_MVSDK_DIR))
    end
    for _, evn in ipairs({"MVSDK_DIR", "MINDVISION_DIR"}) do
        local ev = os.getenv(evn)
        if ev and #ev > 0 then table.insert(roots, expand_home(ev)) end
    end
    if #home > 0 then
        table.insert(roots, path.join(home, "MVSDK"))
        table.insert(roots, path.join(home, "mvsdk"))
        for _, d in ipairs(os.dirs(path.join(home, "linuxSDK*")) or {}) do
            table.insert(roots, d)
        end
    end
    table.insert(roots, "/opt/MindVision")
    table.insert(roots, "/usr/local")
    table.insert(roots, "/usr")

    local subdirs = is_arm64
        and {"lib/arm64", "lib/aarch64", "lib/aarch64-linux-gnu", "lib", "arm64", "aarch64"}
        or  {"lib/x64", "lib/x86_64", "lib/x86_64-linux-gnu", "lib64", "lib", "x64", "x86_64"}

    local finc, flib = nil, nil
    for _, root in ipairs(roots) do
        if os.isdir(root) then
            local inc, libd = nil, nil
            for _, ci in ipairs({path.join(root, "include"), root}) do
                if os.isfile(path.join(ci, "CameraApi.h")) then inc = ci; break end
            end
            for _, sub in ipairs(subdirs) do
                local cl = path.join(root, sub)
                if os.isfile(path.join(cl, "libMVSDK.so")) or os.isfile(path.join(cl, "libMVSDK.a")) then
                    libd = cl; break
                end
            end
            if inc and not finc then finc = inc end
            if libd and not flib then flib = libd end
            if inc and libd then finc, flib = inc, libd; break end
        end
    end
    if not finc or not flib then
        raise("ERROR: BuildSystem + MindVision SDK not found for " .. arch .. ". Check config/build_config.lua.")
    end
    target:add("defines", "TAV_WITH_MVSDK=1")
    target:add("includedirs", finc)
    target:add("linkdirs", flib)
    target:add("rpathdirs", flib)
    target:add("links", "MVSDK")
end

function configure_ros2(target, cfg)
    if not flag_on(cfg.ENABLE_ROS2_BRIDGE) then return end
    local roots = {}
    for p in string.gmatch(os.getenv("AMENT_PREFIX_PATH") or "", "[^:]+") do
        if os.isdir(p) then table.insert(roots, p) end
    end
    for _, d in ipairs({"/opt/ros/jazzy", "/opt/ros/humble", "/opt/ros/iron"}) do
        if os.isdir(d) then table.insert(roots, d) end
    end
    local ok = false
    for _, r in ipairs(roots) do
        local ib, lb = path.join(r, "include"), path.join(r, "lib")
        if os.isdir(ib) and os.isdir(lb) then
            for _, sub in ipairs({"rclcpp", "rcl", "rcutils", "rmw", "geometry_msgs", "std_msgs",
                                  "builtin_interfaces", "rosidl_runtime_cpp", "rosidl_runtime_c"}) do
                if os.isdir(path.join(ib, sub)) then target:add("includedirs", path.join(ib, sub)) end
            end
            target:add("includedirs", ib)
            target:add("linkdirs", lb)
            target:add("rpathdirs", lb)
            ok = true
        end
    end
    if not ok then
        raise("ERROR: BuildSystem + ROS2 environment not found while ENABLE_ROS2_BRIDGE=1.")
    end
    target:add("links", "rclcpp", "rcl", "rcutils", "geometry_msgs__rosidl_typesupport_cpp")
end

function configure_observer_pkgs(find_package, target)
    try_pkg(find_package, target, {"pkgconfig::eigen3", "cmake::Eigen3"}, {"/usr/include/eigen3", "/usr/local/include/eigen3"}, {})
    try_pkg(find_package, target, {"pkgconfig::yaml-cpp", "cmake::yaml-cpp"}, {}, {"yaml-cpp"})
    try_pkg(find_package, target, {"pkgconfig::fmt", "cmake::fmt"}, {}, {"fmt"})
    try_pkg(find_package, target, {"pkgconfig::nlohmann_json", "cmake::nlohmann_json"}, {}, {})
end

