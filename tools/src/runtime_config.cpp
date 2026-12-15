#include "tools/config.hpp"
#include "tools/log.hpp"
#include "tools/yaml_parser.hpp"

#include <filesystem>
#include <fstream>

namespace fs = std::filesystem;

namespace tools {
namespace cfg {

bool Loader::load_runtime_config(const std::string& path, RuntimeConfig& out) {
    const std::string resolved = resolve_project_path(path);
    YamlMap kv;
    if (!parse_flat_yaml(resolved, kv)) {
        RM_WARN_DETAIL("ConfigLoader", "Failed to open runtime configuration file", resolved);
        return false;
    }

 // 1. 系统调度配置
    out.scheduler.enable_thread_opt = parse_flag01(kv, "enable_thread_opt", out.scheduler.enable_thread_opt);
    out.scheduler.enable_cpu_core_limit =
        parse_flag01(kv, "enable_cpu_core_limit", out.scheduler.enable_cpu_core_limit);
    out.scheduler.max_cpu_cores = parse_int(kv, "max_cpu_cores", out.scheduler.max_cpu_cores);
    out.scheduler.cpu_core_start_index =
        parse_int(kv, "cpu_core_start_index", out.scheduler.cpu_core_start_index);
    out.scheduler.enable_gpu_accel = parse_flag01(kv, "enable_gpu_accel", out.scheduler.enable_gpu_accel);
    out.scheduler.enable_gpu_force = parse_flag01(kv, "enable_gpu_force", out.scheduler.enable_gpu_force);

 // 2. 检测与资产配置
    out.det_model_path = parse_string(kv, "det_model_path", out.det_model_path);
    out.corner_model_path = parse_string(kv, "corner_model_path", out.corner_model_path);
    out.templates_path = parse_string(kv, "templates_path", out.templates_path);
    out.det_width = parse_int(kv, "det_width", out.det_width);
    out.det_height = parse_int(kv, "det_height", out.det_height);
    out.det_conf_thresh = static_cast<float>(parse_double(kv, "det_conf_thresh", out.det_conf_thresh));
    out.det_nms_thresh = static_cast<float>(parse_double(kv, "det_nms_thresh", out.det_nms_thresh));
    out.det_use_gray = parse_flag01(kv, "det_use_gray", out.det_use_gray);
    out.det_use_joint_edge = parse_flag01(kv, "det_use_joint_edge", out.det_use_joint_edge);
    out.enemy_color = parse_string(kv, "enemy_color", out.enemy_color);
    out.color_mode = parse_string(kv, "color_mode", out.color_mode);
    out.fallback_to_enemy_color = parse_flag01(kv, "fallback_to_enemy_color", out.fallback_to_enemy_color);
    out.one_as_big_armor = parse_flag01(kv, "one_as_big_armor", out.one_as_big_armor);

 // 3. Pure-M1 位姿配置
    out.enable_corner_prior = parse_flag01(kv, "enable_corner_prior", out.enable_corner_prior);
    out.enable_fast_1d_edge = parse_flag01(kv, "enable_fast_1d_edge", out.enable_fast_1d_edge);
    out.enable_m1_gate = parse_flag01(kv, "enable_m1_gate", out.enable_m1_gate);
    out.m1_min_edge_frac = parse_double(kv, "m1_min_edge_frac", out.m1_min_edge_frac);
    out.m1_max_edge_med_px = parse_double(kv, "m1_max_edge_med_px", out.m1_max_edge_med_px);
    out.m1_min_phot_contrast = parse_double(kv, "m1_min_phot_contrast", out.m1_min_phot_contrast);
    out.enable_m1_prior = parse_flag01(kv, "enable_m1_prior", out.enable_m1_prior);
    out.m1_prior_rot_penalty = parse_double(kv, "m1_prior_rot_penalty", out.m1_prior_rot_penalty);
    out.m1_prior_trans_penalty = parse_double(kv, "m1_prior_trans_penalty", out.m1_prior_trans_penalty);
    out.enable_m1_track = parse_flag01(kv, "enable_m1_track", out.enable_m1_track);
    out.m1_redetect_every = parse_int(kv, "m1_redetect_every", out.m1_redetect_every);
    out.max_targets_per_frame = parse_int(kv, "max_targets_per_frame", out.max_targets_per_frame);

 // 4. 车体估计与火控配置
    out.use_g5_imm_ukf = parse_flag01(kv, "use_g5_imm_ukf", out.use_g5_imm_ukf);
    out.use_optimize_yaw = parse_flag01(kv, "use_optimize_yaw", out.use_optimize_yaw);
    out.min_detect_count = parse_int(kv, "min_detect_count", out.min_detect_count);
    out.max_temp_lost_count = parse_int(kv, "max_temp_lost_count", out.max_temp_lost_count);
    out.outpost_max_temp_lost_count =
        parse_int(kv, "outpost_max_temp_lost_count", out.outpost_max_temp_lost_count);
    out.enable_tinympc_planner = parse_flag01(kv, "enable_tinympc_planner", out.enable_tinympc_planner);
    out.bullet_speed = parse_double(kv, "bullet_speed", out.bullet_speed);
    out.yaw_offset = parse_double(kv, "yaw_offset", out.yaw_offset);
    out.pitch_offset = parse_double(kv, "pitch_offset", out.pitch_offset);
    out.comming_angle = parse_double(kv, "comming_angle", out.comming_angle);
    out.leaving_angle = parse_double(kv, "leaving_angle", out.leaving_angle);
    out.decision_speed = parse_double(kv, "decision_speed", out.decision_speed);
    out.high_speed_delay_time = parse_double(kv, "high_speed_delay_time", out.high_speed_delay_time);
    out.low_speed_delay_time = parse_double(kv, "low_speed_delay_time", out.low_speed_delay_time);
    out.first_tolerance = parse_double(kv, "first_tolerance", out.first_tolerance);
    out.second_tolerance = parse_double(kv, "second_tolerance", out.second_tolerance);
    out.judge_distance = parse_double(kv, "judge_distance", out.judge_distance);
    out.auto_fire = parse_flag01(kv, "auto_fire", out.auto_fire);
    out.fire_thresh = parse_double(kv, "fire_thresh", out.fire_thresh);
    out.max_yaw_acc = parse_double(kv, "max_yaw_acc", out.max_yaw_acc);
    parse_double_array(kv, "Q_yaw", out.Q_yaw);
    parse_double_array(kv, "R_yaw", out.R_yaw);
    out.max_pitch_acc = parse_double(kv, "max_pitch_acc", out.max_pitch_acc);
    parse_double_array(kv, "Q_pitch", out.Q_pitch);
    parse_double_array(kv, "R_pitch", out.R_pitch);

 // 5. 串口与 PID 配置
    out.enable_serial = parse_flag01(kv, "enable_serial", out.enable_serial);
    out.serial_device = parse_string(kv, "serial_device", out.serial_device);
    out.serial_baud = parse_int(kv, "serial_baud", out.serial_baud);
    out.serial_pid.append_newline = (parse_flag01(kv, "serial_append_newline", 0) != 0);
    out.serial_pid.zero_on_lost = (parse_flag01(kv, "serial_zero_on_lost", 0) != 0);
    out.serial_pid.period_ms = parse_int(kv, "serial_period_ms", out.serial_pid.period_ms);
    out.serial_pid.target_timeout_ms =
        parse_int(kv, "serial_target_timeout_ms", out.serial_pid.target_timeout_ms);
    out.serial_pid.setpoint_lpf_alpha =
        parse_double(kv, "pid_setpoint_lpf_alpha", out.serial_pid.setpoint_lpf_alpha);
    out.serial_pid.yaw.kp = parse_double(kv, "pid_yaw_kp", out.serial_pid.yaw.kp);
    out.serial_pid.yaw.ki = parse_double(kv, "pid_yaw_ki", out.serial_pid.yaw.ki);
    out.serial_pid.yaw.kd = parse_double(kv, "pid_yaw_kd", out.serial_pid.yaw.kd);
    out.serial_pid.pitch.kp = parse_double(kv, "pid_pitch_kp", out.serial_pid.pitch.kp);
    out.serial_pid.pitch.ki = parse_double(kv, "pid_pitch_ki", out.serial_pid.pitch.ki);
    out.serial_pid.pitch.kd = parse_double(kv, "pid_pitch_kd", out.serial_pid.pitch.kd);
    const double iz = parse_double(kv, "pid_i_zone_deg", out.serial_pid.yaw.i_zone_deg);
    const double im = parse_double(kv, "pid_i_max_deg", out.serial_pid.yaw.i_max_deg);
    const double db = parse_double(kv, "pid_deadband_deg", out.serial_pid.yaw.deadband_deg);
    out.serial_pid.yaw.i_zone_deg = out.serial_pid.pitch.i_zone_deg = iz;
    out.serial_pid.yaw.i_max_deg = out.serial_pid.pitch.i_max_deg = im;
    out.serial_pid.yaw.deadband_deg = out.serial_pid.pitch.deadband_deg = db;
    out.serial_pid.yaw.max_out_deg =
        parse_double(kv, "pid_yaw_max_out_deg", out.serial_pid.yaw.max_out_deg);
    out.serial_pid.pitch.max_out_deg =
        parse_double(kv, "pid_pitch_max_out_deg", out.serial_pid.pitch.max_out_deg);

 // 6. 可视化与录屏配置
    out.enable_window = parse_flag01(kv, "enable_window", out.enable_window);
    out.enable_record = parse_flag01(kv, "enable_record", out.enable_record);
    out.output_path = parse_string(kv, "output_path", out.output_path);
    out.output_max_frames = parse_int(kv, "output_max_frames", out.output_max_frames);
    return true;
}

std::string Loader::export_sp_compat_yaml(const CameraConfig& cam,
                                                const RuntimeConfig& rt,
                                                const std::string& out_yaml_path) {
    fs::path dst(out_yaml_path);
    if (dst.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
    }
    std::ofstream ofs(dst);
    if (!ofs.is_open()) {
        RM_WARN_DETAIL("ConfigLoader", "Failed to write merged sp_port compatibility YAML", dst.string());
        return "";
    }

    const std::string gpu_str =
        (rt.scheduler.enable_gpu_accel == 0)
            ? "off"
            : (rt.scheduler.enable_gpu_force != 0 ? "on" : "auto");

    ofs << "enemy_color: \"" << rt.enemy_color << "\"\n";
    ofs << "ifl_color_mode: \"" << rt.color_mode << "\"\n";
    ofs << "ifl_fallback_to_enemy_color: " << (rt.fallback_to_enemy_color ? "true" : "false") << "\n";
    ofs << "ifl_model_path: \"" << resolve_project_path(rt.det_model_path) << "\"\n";
    ofs << "ifl_corner_model_path: \""
        << (rt.enable_corner_prior ? resolve_project_path(rt.corner_model_path) : "") << "\"\n";
    ofs << "ifl_templates_path: \"" << resolve_project_path(rt.templates_path) << "\"\n";
    ofs << "ifl_det_w: " << rt.det_width << "\n";
    ofs << "ifl_det_h: " << rt.det_height << "\n";
    ofs << "ifl_conf: " << rt.det_conf_thresh << "\n";
    ofs << "ifl_nms: " << rt.det_nms_thresh << "\n";
    ofs << "ifl_use_gray: " << (rt.det_use_gray ? "true" : "false") << "\n";
    ofs << "ifl_use_joint_edge: " << (rt.det_use_joint_edge ? "true" : "false") << "\n";
    ofs << "ifl_gpu_mode: \"" << gpu_str << "\"\n";
    ofs << "ifl_use_undistort: " << (cam.enable_undistort ? "true" : "false") << "\n";
    ofs << "ifl_one_as_big: " << (rt.one_as_big_armor ? "true" : "false") << "\n";
    ofs << "m1_gate_enable: " << (rt.enable_m1_gate ? "true" : "false") << "\n";
    ofs << "m1_min_edge_frac: " << rt.m1_min_edge_frac << "\n";
    ofs << "m1_max_edge_med_px: " << rt.m1_max_edge_med_px << "\n";
    ofs << "m1_min_phot_contrast: " << rt.m1_min_phot_contrast << "\n";
    ofs << "m1_prior_enable: " << (rt.enable_m1_prior ? "true" : "false") << "\n";
    ofs << "m1_prior_rot_penalty: " << rt.m1_prior_rot_penalty << "\n";
    ofs << "m1_prior_trans_penalty: " << rt.m1_prior_trans_penalty << "\n";
    ofs << "m1_track: " << (rt.enable_m1_track ? "true" : "false") << "\n";
    ofs << "m1_fast_1d: " << (rt.enable_fast_1d_edge ? "true" : "false") << "\n";
    ofs << "m1_redetect_every: " << rt.m1_redetect_every << "\n";
    ofs << "use_optimize_yaw: " << (rt.use_optimize_yaw ? "true" : "false") << "\n";
    ofs << "observer_type: \"" << (rt.use_g5_imm_ukf ? "imm_ukf" : "ekf") << "\"\n";
    ofs << "min_detect_count: " << rt.min_detect_count << "\n";
    ofs << "max_temp_lost_count: " << rt.max_temp_lost_count << "\n";
    ofs << "outpost_max_temp_lost_count: " << rt.outpost_max_temp_lost_count << "\n";
    ofs << "yaw_offset: " << rt.yaw_offset << "\n";
    ofs << "pitch_offset: " << rt.pitch_offset << "\n";
    ofs << "comming_angle: " << rt.comming_angle << "\n";
    ofs << "leaving_angle: " << rt.leaving_angle << "\n";
    ofs << "decision_speed: " << rt.decision_speed << "\n";
    ofs << "high_speed_delay_time: " << rt.high_speed_delay_time << "\n";
    ofs << "low_speed_delay_time: " << rt.low_speed_delay_time << "\n";
    ofs << "first_tolerance: " << rt.first_tolerance << "\n";
    ofs << "second_tolerance: " << rt.second_tolerance << "\n";
    ofs << "judge_distance: " << rt.judge_distance << "\n";
    ofs << "auto_fire: " << (rt.auto_fire ? "true" : "false") << "\n";
    ofs << "fire_thresh: " << rt.fire_thresh << "\n";
    ofs << "max_yaw_acc: " << rt.max_yaw_acc << "\n";
    write_yaml_array(ofs, "Q_yaw", rt.Q_yaw);
    write_yaml_array(ofs, "R_yaw", rt.R_yaw);
    ofs << "max_pitch_acc: " << rt.max_pitch_acc << "\n";
    write_yaml_array(ofs, "Q_pitch", rt.Q_pitch);
    write_yaml_array(ofs, "R_pitch", rt.R_pitch);
    write_yaml_array(ofs, "R_gimbal2imubody", cam.R_gimbal2imubody);
    write_yaml_array(ofs, "camera_matrix", cam.camera_matrix);
    write_yaml_array(ofs, "distort_coeffs", cam.distort_coeffs);
    write_yaml_array(ofs, "R_camera2gimbal", cam.R_camera2gimbal);
    write_yaml_array(ofs, "t_camera2gimbal", cam.t_camera2gimbal);
    write_yaml_array(ofs, "t_muzzle2gimbal", cam.t_muzzle2gimbal);
    ofs << "bullet_speed: " << rt.bullet_speed << "\n";
    return dst.string();
}

}  // namespace cfg
}  // namespace tools
