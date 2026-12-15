/*
================================================================================
 文件名：config_loader.hpp
 功 能：统一零依赖 YAML 配置文件加载器
 说 明
 1. 严格分别读取 `config/camera_config.yaml` 与 `config/runtime_config.yaml`。
 2. 不强依赖第三方 yaml-cpp，传统无车体估计模式也可直接解析全部 1/0 开关与数组。
 3. 在启用车体估计模式时，可自动合成兼容 sp_port
 的临时 YAML 文件，保证“单一数据源”，杜绝两份配置不同步。
================================================================================
*/

#pragma once

#include "tools/sched.hpp"
#include "tav_pose/ttl_serial.hpp"
#include "tav_pose/types.hpp"

#include <array>
#include <string>
#include <vector>

namespace tools {
namespace cfg {

struct CameraConfig {
    int input_mode = 0;               // 0=Camera, 1=Video, 2=Image
    std::string video_path;
    std::string image_path;

    double exposure_us = 10000.0;     // 默认 10ms 曝光
    int cam_width = 640;
    int cam_height = 480;
    double target_fps = 60.0;
    int grab_timeout_ms = 50;

    int enable_downsample = 1;        // 1=640x480 -> 448x336, 0=关闭
    int stream_width = 448;
    int stream_height = 336;
    int enable_undistort = 1;         // 1=开启去畸变, 0=关闭

    std::array<double, 9> camera_matrix{
        1757.35, 0.0, 639.50,
        0.0, 1754.99, 511.50,
        0.0, 0.0, 1.0
    };
    std::array<double, 5> distort_coeffs{-0.0369, -0.2629, 0.00549, -0.00169, 1.609};

    std::array<double, 9> R_camera2gimbal{
        0.0, 0.0, 1.0,
       -1.0, 0.0, 0.0,
        0.0,-1.0, 0.0
    };
    std::array<double, 9> R_gimbal2imubody{
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    std::array<double, 3> t_camera2gimbal{0.124, 0.0, -0.084};
    std::array<double, 3> t_muzzle2gimbal{0.200, 0.0, -0.030};

 /// 生成基准 1280x1024 相机内参结构
    tav_pose::CameraIntrinsics to_base_intrinsics() const;
};

/// 运行时算法、火控与串口配置结构体
struct RuntimeConfig {
    tools::sched::Config scheduler;

    // 检测与资产路径
    std::string det_model_path = "assets/ifl_net_v2_digit_only_448x336.onnx";
    std::string corner_model_path = "assets/roi_corner_v2_64x64.onnx";
    std::string templates_path = "assets/templates.csv";
    int det_width = 448;
    int det_height = 336;
    float det_conf_thresh = 0.45f;
    float det_nms_thresh = 0.45f;
    int det_use_gray = 0;
    int det_use_joint_edge = 1;
    std::string enemy_color = "red";
    std::string color_mode = "auto";
    int fallback_to_enemy_color = 1;
    int one_as_big_armor = 1;

 // Pure-M1 6DoF 位姿配置
    int enable_corner_prior = 1;
    int enable_fast_1d_edge = 1;
    int enable_m1_gate = 1;
    double m1_min_edge_frac = 0.28;
    double m1_max_edge_med_px = 2.00;
    double m1_min_phot_contrast = 4.0;
    int enable_m1_prior = 1;
    double m1_prior_rot_penalty = 0.35;
    double m1_prior_trans_penalty = 0.015;
    int enable_m1_track = 0;
    int m1_redetect_every = 15;
    int max_targets_per_frame = 0;

 // 车体状态估计与火控配置
    int use_g5_imm_ukf = 1;
    int use_optimize_yaw = 0;
    int min_detect_count = 5;
    int max_temp_lost_count = 15;
    int outpost_max_temp_lost_count = 75;
    int enable_tinympc_planner = 0;
    double bullet_speed = 25.0;
    double yaw_offset = 0.0;
    double pitch_offset = 0.0;
    double comming_angle = 55.0;
    double leaving_angle = 20.0;
    double decision_speed = 7.0;
    double high_speed_delay_time = 0.0;
    double low_speed_delay_time = 0.0;
    double first_tolerance = 3.0;
    double second_tolerance = 2.0;
    double judge_distance = 2.0;
    int auto_fire = 0;
    double fire_thresh = 0.0035;
    double max_yaw_acc = 50.0;
    std::array<double, 2> Q_yaw{9e6, 0.0};
    std::array<double, 1> R_yaw{1.0};
    double max_pitch_acc = 100.0;
    std::array<double, 2> Q_pitch{9e6, 0.0};
    std::array<double, 1> R_pitch{1.0};

 // 串口与 50Hz PID 配置
    int enable_serial = 1;
    std::string serial_device = "auto";
    int serial_baud = 115200;
    tav_pose::SerialPidConfig serial_pid;

 // 可视化与录屏配置
    int enable_window = 1;
    int enable_record = 0;
    std::string output_path;
    int output_max_frames = 0;
};

class Loader {
public:
    static std::string resolve_project_path(const std::string& rel_or_abs);
    static bool load_camera_config(const std::string& path, CameraConfig& out);
    static bool load_runtime_config(const std::string& path, RuntimeConfig& out);
    static std::string export_sp_compat_yaml(const CameraConfig& cam,
                                             const RuntimeConfig& rt,
                                             const std::string& out_yaml_path = "logs/.merged_sp_runtime.yaml");
};

}  // namespace cfg
}  // namespace tools

