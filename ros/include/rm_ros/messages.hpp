/*
================================================================================
 文件名：messages.hpp
 功 能：类 ROS 节点间标准化消息定义
 说 明
 1. 所有节点仅通过本文件定义的消息结构体交互，彻底消除模块间隐式状态耦合。
 2. 消息字段命名与时间戳风格与 ROS2 sensor_msgs / geometry_msgs 保持语义兼容。
================================================================================
*/

#pragma once

#include "tav_pose/mv_camera.hpp"
#include "tav_pose/types.hpp"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace rm::ros {

/// 标准时间戳
using TimePoint = std::chrono::steady_clock::time_point;

/// [Topic: /rm_vision/image_frame] CameraNode 输出的标准图像帧消息
struct ImageFrameMsg {
    uint64_t seq = 0;
    TimePoint stamp{};               // 图像到达时间
    TimePoint exposure_mid_stamp{};  // 曝光中点时间
    cv::Mat bgr;                     // 原始或降采样后的 BGR 图像
    cv::Mat undistorted_bgr;         // 去畸变后的 BGR 图像
    tav_pose::CameraIntrinsics active_K;
    tav_pose::MvResolutionInfo mv_res;
    bool from_camera = false;
    bool eof = false;
};

/// [Topic: /rm_vision/detections] DetectorNode 输出的目标框消息
struct DetectionArrayMsg {
    uint64_t seq = 0;
    TimePoint stamp{};
    std::vector<tav_pose::Detection> detections;
    double det_ms = 0.0;
};

/// 单块装甲板的 6DoF 位姿结果
struct PoseItemMsg {
    tav_pose::Detection det;
    tav_pose::PoseResult pose;
    bool passed_gate = false;
    bool used_prior = false;
};

/// [Topic: /rm_vision/armor_poses] PoseNode 输出的 6DoF 位姿数组消息
struct PoseArrayMsg {
    uint64_t seq = 0;
    TimePoint stamp{};
    std::vector<PoseItemMsg> items;
    int accepted_count = 0;
    int rejected_count = 0;
    int prior_used_count = 0;
    double solve_ms = 0.0;
};

/// [Topic: /rm_vision/aim_command] 火控/观测器输出给 ControlNode 与 ROS2 的标准瞄准指令
struct AimCommandMsg {
    uint64_t seq = 0;
    TimePoint stamp{};
    bool valid = false;
    bool shoot = false;
    bool has_world_setpoint = false;  // true=世界系绝对角闭环PID, false=相对角增量
    double world_yaw_deg = 0.0;       // 左正右负 (deg)
    double world_pitch_deg = 0.0;     // 下正上负 (deg)
    double delta_yaw_deg = 0.0;       // 相对云台偏航增量 (deg)
    double delta_pitch_deg = 0.0;     // 相对云台俯仰增量 (deg)
    double target_dist_m = 0.0;
    std::string tracker_state = "direct";  // "direct" | "lost" | "detecting" | "tracking" | "temp_lost"
    std::string observer_tag = "NONE";     // "NONE" | "SP25_EKF" | "G5_IMM_UKF"
    double nis = 0.0;
};

}  // namespace rm {
namespace ros

