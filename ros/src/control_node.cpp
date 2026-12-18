#include "rm_ros/control_node.hpp"
#include "tools/log.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace rm::ros {
namespace {

constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

double wrap_deg_180(double deg) {
    while (deg > 180.0) deg -= 360.0;
    while (deg < -180.0) deg += 360.0;
    return deg;
}

std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

}  // namespace

ControlNode::ControlNode(tools::cfg::CameraConfig cam_cfg, tools::cfg::RuntimeConfig rt_cfg)
    : cam_cfg_(std::move(cam_cfg)), rt_cfg_(std::move(rt_cfg)) {}

bool ControlNode::try_open_serial(bool log_on_fail) {
    if (auto_serial_) {
        if (serial_.open_auto(rt_cfg_.serial_baud)) {
            serial_.start_pid_tx_loop(rt_cfg_.serial_pid);
            RM_INFO("ControlNode", "Connected USB-CDC/TTL serial device=" + serial_.device_path());
            return true;
        }
        if (log_on_fail) {
            RM_WARN("ControlNode",
                    "TTL serial auto-probe found no device; running in vision-only mode");
        }
        return false;
    }

    std::string err;
    if (serial_.open(rt_cfg_.serial_device, rt_cfg_.serial_baud, &err)) {
        serial_.start_pid_tx_loop(rt_cfg_.serial_pid);
        RM_INFO("ControlNode", "Connected serial device=" + serial_.device_path());
        return true;
    }
    if (log_on_fail) {
        RM_WARN_DETAIL("ControlNode",
                       "Failed to open configured TTL serial device; running in vision-only mode",
                       rt_cfg_.serial_device + ": " + err);
    }
    return false;
}

void ControlNode::ensure_serial_connected() {
    if (!serial_enabled_) return;
    if (serial_.is_open() && !serial_.is_link_lost()) return;

    const TimePoint now = std::chrono::steady_clock::now();
    if (last_reconnect_attempt_ != TimePoint{} &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - last_reconnect_attempt_).count() < 1000) {
        return;
    }
    last_reconnect_attempt_ = now;
    if (serial_.is_link_lost()) {
        RM_WARN_THROTTLED("ControlNode", "Serial link lost; attempting reconnect", 2000);
        serial_.close();
    }
    try_open_serial(false);
}

bool ControlNode::init() {
    ready_ = true;  // 即使无串口硬件，视觉闭环仍可降级为纯视觉模式运行
    serial_enabled_ = false;
    auto_serial_ = false;
    last_reconnect_attempt_ = TimePoint{};

    if (rt_cfg_.enable_serial == 0) {
        return true;
    }

    const std::string low = to_lower_copy(rt_cfg_.serial_device);
    if (low == "off" || low == "none" || low == "false" || low == "0") {
        return true;
    }

    serial_enabled_ = true;
    auto_serial_ = (low == "auto");
    try_open_serial(true);
    last_reconnect_attempt_ = std::chrono::steady_clock::now();
    return true;
}

void ControlNode::shutdown() {
    serial_.close();
    serial_enabled_ = false;
    ready_ = false;
}

AimCommandMsg ControlNode::compute_direct_aim(const PoseArrayMsg& poses) const {
    AimCommandMsg cmd;
    cmd.seq = poses.seq;
    cmd.stamp = poses.stamp;
    cmd.tracker_state = "direct";
    cmd.observer_tag = "NONE";

 // 选择通过门控且离图像中心/相机最近的有效装甲板
    const PoseItemMsg* best = nullptr;
    double best_dist_mm = 1e12;
    for (const auto& item : poses.items) {
        if (!item.passed_gate || !item.pose.valid) continue;
        const double tz = item.pose.tvec[2];
        if (!std::isfinite(tz) || tz <= 100.0) continue;
        const double d = std::sqrt(item.pose.tvec[0] * item.pose.tvec[0] +
                                   item.pose.tvec[1] * item.pose.tvec[1] +
                                   tz * tz);
        if (d < best_dist_mm) {
            best_dist_mm = d;
            best = &item;
        }
    }

    if (!best) {
        return cmd;
    }

 // 相机系 -> 云台 FLU 系
    const double cam_x_mm = best->pose.tvec[0];
    const double cam_y_mm = best->pose.tvec[1];
    const double cam_z_mm = best->pose.tvec[2];

    const double p_cam_flu_x = cam_z_mm;
    const double p_cam_flu_y = -cam_x_mm;
    const double p_cam_flu_z = -cam_y_mm;

 // 转换到 IMU/枪口参考坐标
    const double dx_mm =
        p_cam_flu_x + (cam_cfg_.t_camera2gimbal[0] - cam_cfg_.t_muzzle2gimbal[0]) * 1000.0;
    const double dy_mm =
        p_cam_flu_y + (cam_cfg_.t_camera2gimbal[1] - cam_cfg_.t_muzzle2gimbal[1]) * 1000.0;
    const double dz_mm =
        p_cam_flu_z + (cam_cfg_.t_camera2gimbal[2] - cam_cfg_.t_muzzle2gimbal[2]) * 1000.0;

    if (dx_mm <= 50.0) {
        RM_WARN_THROTTLED("ControlNode", "Target depth behind muzzle plane in direct aim", 2000);
        return cmd;
    }

    const double horiz_mm = std::hypot(dx_mm, dy_mm);
    const double dyaw_deg = std::atan2(dy_mm, dx_mm) * kRad2Deg + rt_cfg_.yaw_offset;
 // 云台俯仰约定：下正上负，故取 -atan2
    const double dpitch_deg = -std::atan2(dz_mm, horiz_mm) * kRad2Deg + rt_cfg_.pitch_offset;

    if (!std::isfinite(dyaw_deg) || !std::isfinite(dpitch_deg)) {
        RM_WARN_THROTTLED("ControlNode", "Non-finite direct aim angle computed", 2000);
        return cmd;
    }

    cmd.valid = true;
    cmd.delta_yaw_deg = dyaw_deg;
    cmd.delta_pitch_deg = dpitch_deg;
    cmd.target_dist_m = best_dist_mm * 1e-3;

    const tav_pose::GimbalFeedback fb = serial_.latest_feedback();
    if (fb.valid && std::isfinite(fb.yaw_deg) && std::isfinite(fb.pitch_deg)) {
        cmd.has_world_setpoint = true;
        cmd.world_yaw_deg = wrap_deg_180(fb.yaw_deg + dyaw_deg);
        cmd.world_pitch_deg = fb.pitch_deg + dpitch_deg;
    }
    return cmd;
}

void ControlNode::dispatch_command(const AimCommandMsg& cmd) {
    ensure_serial_connected();
    if (!serial_.is_open() || serial_.is_link_lost()) {
        return;
    }
    tav_pose::SerialAimTarget tgt;
    if (cmd.valid && std::isfinite(cmd.delta_yaw_deg) && std::isfinite(cmd.delta_pitch_deg)) {
        tgt.valid = true;
        tgt.has_world_setpoint = cmd.has_world_setpoint;
        tgt.world_yaw_deg = cmd.world_yaw_deg;
        tgt.world_pitch_deg = cmd.world_pitch_deg;
        tgt.fallback_dyaw_deg = cmd.delta_yaw_deg;
        tgt.fallback_dpitch_deg = cmd.delta_pitch_deg;
        tgt.update_time = std::chrono::steady_clock::now();
    }
    serial_.update_aim_target(tgt);
}

tav_pose::GimbalFeedback ControlNode::latest_feedback() const {
    return serial_.latest_feedback();
}

tav_pose::GimbalFeedback ControlNode::feedback_at(TimePoint t) const {
    return serial_.feedback_at(t);
}

tav_pose::SerialTxStatus ControlNode::latest_tx_status() const {
    return serial_.latest_tx_status();
}

}  // namespace rm::ros

