#include "tools/config.hpp"
#include "tools/log.hpp"
#include "tools/yaml_parser.hpp"

#include <filesystem>

namespace fs = std::filesystem;

namespace tools {
namespace cfg {

tav_pose::CameraIntrinsics CameraConfig::to_base_intrinsics() const {
    tav_pose::CameraIntrinsics K;
    K.fx = camera_matrix[0];
    K.fy = camera_matrix[4];
    K.cx = camera_matrix[2];
    K.cy = camera_matrix[5];
    K.k1 = distort_coeffs[0];
    K.k2 = distort_coeffs[1];
    K.p1 = distort_coeffs[2];
    K.p2 = distort_coeffs[3];
    K.k3 = distort_coeffs[4];
    return K;
}

std::string Loader::resolve_project_path(const std::string& rel_or_abs) {
    if (rel_or_abs.empty()) return "";
    fs::path p(rel_or_abs);
    if (p.is_absolute() && fs::exists(p)) return p.string();
    if (fs::exists(p)) return p.string();

#ifdef RM_DEPLOY_ROOT_DIR
    {
        fs::path root_p = fs::path(RM_DEPLOY_ROOT_DIR) / p;
        if (fs::exists(root_p)) return root_p.string();
    }
#endif

    fs::path cur = fs::current_path();
    for (int up = 0; up < 3; ++up) {
        fs::path cand = cur / p;
        if (fs::exists(cand)) return cand.string();
        if (!cur.has_parent_path()) break;
        cur = cur.parent_path();
    }
    return rel_or_abs;
}

bool Loader::load_camera_config(const std::string& path, CameraConfig& out) {
    const std::string resolved = resolve_project_path(path);
    YamlMap kv;
    if (!parse_flat_yaml(resolved, kv)) {
        RM_WARN_DETAIL("ConfigLoader", "Failed to open camera configuration file", resolved);
        return false;
    }

    out.input_mode = parse_int(kv, "input_mode", out.input_mode);
    out.video_path = parse_string(kv, "video_path", out.video_path);
    out.image_path = parse_string(kv, "image_path", out.image_path);
    out.exposure_us = parse_double(kv, "exposure_us", out.exposure_us);
    out.cam_width = parse_int(kv, "cam_width", out.cam_width);
    out.cam_height = parse_int(kv, "cam_height", out.cam_height);
    out.target_fps = parse_double(kv, "target_fps", out.target_fps);
    out.grab_timeout_ms = parse_int(kv, "grab_timeout_ms", out.grab_timeout_ms);
    out.enable_downsample = parse_flag01(kv, "enable_downsample", out.enable_downsample);
    out.stream_width = parse_int(kv, "stream_width", out.stream_width);
    out.stream_height = parse_int(kv, "stream_height", out.stream_height);
    out.enable_undistort = parse_flag01(kv, "enable_undistort", out.enable_undistort);

    parse_double_array(kv, "camera_matrix", out.camera_matrix);
    parse_double_array(kv, "distort_coeffs", out.distort_coeffs);
    parse_double_array(kv, "R_camera2gimbal", out.R_camera2gimbal);
    parse_double_array(kv, "R_gimbal2imubody", out.R_gimbal2imubody);
    parse_double_array(kv, "t_camera2gimbal", out.t_camera2gimbal);
    parse_double_array(kv, "t_muzzle2gimbal", out.t_muzzle2gimbal);
    return true;
}

}  // namespace cfg
}  // namespace tools

