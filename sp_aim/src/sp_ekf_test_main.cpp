#include <fmt/core.h>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>

#include "sp_new/m1_tracker.hpp"
#include "sp_new/pure_m1_bridge.hpp"
#include "sp_new/vis_helper.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tav_pose/mv_camera.hpp"
#include "tav_pose/ttl_serial.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

namespace {

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_signal(int) { g_stop_requested = 1; }

const std::string kKeys =
    "{help h usage ?   |                           | Show usage }"
    "{config c         | sp_aim/configs/sp_ekf_test.yaml | YAML config path }"
    "{camera           | false                     | Live MindVision camera + sp_vision EKF test }"
    "{video v          |                           | Offline video file path (.avi/.mp4) }"
    "{imu-txt t        |                           | Optional IMU quaternion log (.txt: t w x y z) }"
    "{out o            |                           | Optional output video path (.avi) }"
    "{exposure         | 10000.0                   | MindVision camera exposure (us) }"
    "{width            | 640                       | Requested camera width (0=full) }"
    "{height           | 480                       | Requested camera height (0=full) }"
    "{no-downsample    | false                     | Disable 448x336 INTER_AREA camera downsample }"
    "{start-index s    | 0                         | Video start frame index }"
    "{end-index e      | 0                         | Video end frame index (0=all) }"
    "{no-color-filter  | false                     | Disable red/blue filtering (for printed B/W targets) }"
    "{optimize-yaw     | false                     | Compare discrete Solver::optimize_yaw vs direct Pure-M1 yaw }"
    "{planner          | false                     | Run migrated TinyMPC Planner alongside Aimer }"
    "{bullet-speed     | -1.0                      | Override bullet speed m/s (<=0 uses YAML or 25.0) }"
    "{serial           | auto                      | TTL serial device (auto|off|/dev/ttyUSB0|...) }"
    "{baud             | 115200                    | TTL serial baud rate }"
    "{serial-nl        | false                     | Append newline after '#' in TX packet }"
    "{serial-zero-lost | false                     | Send r 0.00 0.00 # when no target is tracked }"
    "{serial-period-ms | -1                        | TTL 50Hz PID TX period ms (<=0 uses YAML or 20) }"
    "{track            | false                     | Enable temporal Pure-M1 keyframe tracking }"
    "{no-show          | false                     | Disable cv::imshow window }";

std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

void open_sp_ttl_serial(tav_pose::TtlSerial& serial,
                        const std::string& serial_dev,
                        int baud,
                        bool use_camera) {
    const std::string low = to_lower_copy(serial_dev);
    if (low == "off" || low == "none" || low == "false" || low == "0") {
        return;
    }
    if (low == "auto") {
        if (use_camera) {
            if (serial.open_auto(baud)) {
                tools::logger()->info("[Init] TTL Serial: {} ({} baud)",
                                      serial.device_path(), serial.baud());
            } else {
                tools::logger()->info("[Init] TTL Serial: not found on auto-probe (vision-only)");
            }
        }
        return;
    }
    std::string err;
    if (serial.open(serial_dev, baud, &err)) {
        tools::logger()->info("[Init] TTL Serial: {} ({} baud)",
                              serial.device_path(), serial.baud());
    } else {
        tools::logger()->warn("[Init] TTL Serial open failed ({}): {} (continuing vision-only)",
                              serial_dev, err);
    }
}

tav_pose::CameraIntrinsics scale_camera_intrinsics(const tav_pose::CameraIntrinsics& base,
                                                   const tav_pose::MvResolutionInfo& mv_res,
                                                   const cv::Size& proc_size) {
    tav_pose::CameraIntrinsics K = base;
    if (mv_res.valid && mv_res.fov_width > 0 && mv_res.fov_height > 0 &&
        mv_res.out_width > 0 && mv_res.out_height > 0) {
        const double sx_hw = static_cast<double>(mv_res.out_width) / mv_res.fov_width;
        const double sy_hw = static_cast<double>(mv_res.out_height) / mv_res.fov_height;
        K.fx *= sx_hw;
        K.fy *= sy_hw;
        K.cx = (K.cx - mv_res.h_offset) * sx_hw;
        K.cy = (K.cy - mv_res.v_offset) * sy_hw;

        if (proc_size.width > 0 && proc_size.height > 0 &&
            (proc_size.width != mv_res.out_width || proc_size.height != mv_res.out_height)) {
            const double sx_sw = static_cast<double>(proc_size.width) / mv_res.out_width;
            const double sy_sw = static_cast<double>(proc_size.height) / mv_res.out_height;
            K.fx *= sx_sw;
            K.fy *= sy_sw;
            K.cx *= sx_sw;
            K.cy *= sy_sw;
        }
    }
    return K;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::filesystem::create_directories("logs");

    cv::CommandLineParser cli(argc, argv, kKeys);
    if (cli.has("help")) {
        cli.printMessage();
        return 0;
    }

    const std::string cfg_raw = cli.get<std::string>("config");
    const std::string config_path = sp_new::PureM1ArmorDetector::resolve_path(cfg_raw, "");
    const std::string video_path_raw = cli.get<std::string>("video");
    const bool use_camera = cli.get<bool>("camera") || video_path_raw.empty();
    const std::string video_path = video_path_raw.empty()
                                       ? ""
                                       : sp_new::PureM1ArmorDetector::resolve_path(video_path_raw, config_path);

    std::string imu_path = cli.get<std::string>("imu-txt");
    if (!imu_path.empty()) {
        imu_path = sp_new::PureM1ArmorDetector::resolve_path(imu_path, config_path);
    }

    const std::string out_path = cli.get<std::string>("out");
    const double exposure_us = cli.get<double>("exposure");
    const int req_w = cli.get<int>("width");
    const int req_h = cli.get<int>("height");
    const bool downsample = !cli.get<bool>("no-downsample");
    const int start_index = cli.get<int>("start-index");
    const int end_index = cli.get<int>("end-index");
    const bool use_enemy_color = !cli.get<bool>("no-color-filter");
    const bool optimize_yaw = cli.get<bool>("optimize-yaw");
    const bool use_planner = cli.get<bool>("planner");
    const double bullet_speed_cli = cli.get<double>("bullet-speed");
    const std::string serial_dev = cli.get<std::string>("serial");
    const int serial_baud = cli.get<int>("baud");
    const bool serial_nl = cli.get<bool>("serial-nl");
    const bool serial_zero_lost = cli.get<bool>("serial-zero-lost");
    const int serial_period_cli = cli.get<int>("serial-period-ms");
    const bool m1_track = cli.get<bool>("track");
    const bool no_show = cli.get<bool>("no-show");

    double bullet_speed = 25.0;
    tav_pose::SerialPidConfig pid_cfg;
    pid_cfg.append_newline = serial_nl;
    pid_cfg.zero_on_lost = serial_zero_lost;
    {
        const YAML::Node cfg_yaml = YAML::LoadFile(config_path);
        auto read_d = [&](const char* key, double def_v) -> double {
            return (cfg_yaml[key] && !cfg_yaml[key].IsNull()) ? cfg_yaml[key].as<double>() : def_v;
        };
        auto read_i = [&](const char* key, int def_v) -> int {
            return (cfg_yaml[key] && !cfg_yaml[key].IsNull()) ? cfg_yaml[key].as<int>() : def_v;
        };
        bullet_speed = read_d("bullet_speed", 25.0);
        if (bullet_speed_cli > 0.0) {
            bullet_speed = bullet_speed_cli;
        }
        pid_cfg.period_ms = (serial_period_cli > 0) ? serial_period_cli : read_i("serial_period_ms", 20);
        pid_cfg.target_timeout_ms = read_i("serial_target_timeout_ms", 250);
        pid_cfg.setpoint_lpf_alpha = read_d("pid_setpoint_lpf_alpha", 1.0);
        pid_cfg.yaw.kp = read_d("pid_yaw_kp", 0.42);
        pid_cfg.yaw.ki = read_d("pid_yaw_ki", 0.05);
        pid_cfg.yaw.kd = read_d("pid_yaw_kd", 0.010);
        pid_cfg.pitch.kp = read_d("pid_pitch_kp", 0.38);
        pid_cfg.pitch.ki = read_d("pid_pitch_ki", 0.00);
        pid_cfg.pitch.kd = read_d("pid_pitch_kd", 0.008);
        const double izone = read_d("pid_i_zone_deg", 3.0);
        const double imax = read_d("pid_i_max_deg", 1.0);
        const double db = read_d("pid_deadband_deg", 0.12);
        const double legacy_mout = read_d("pid_max_out_deg", -1.0);
        pid_cfg.yaw.i_zone_deg = pid_cfg.pitch.i_zone_deg = izone;
        pid_cfg.yaw.i_max_deg = pid_cfg.pitch.i_max_deg = imax;
        pid_cfg.yaw.deadband_deg = pid_cfg.pitch.deadband_deg = db;
        pid_cfg.yaw.max_out_deg = (legacy_mout >= 0.0) ? legacy_mout : read_d("pid_yaw_max_out_deg", 30.0);
        pid_cfg.pitch.max_out_deg = (legacy_mout >= 0.0) ? legacy_mout : read_d("pid_pitch_max_out_deg", 10.0);
    }

    std::unique_ptr<tav_pose::MvCamera> mv_cam;
    cv::VideoCapture video_cap;
    std::ifstream imu_stream;
    bool has_imu = false;
    double stream_fps = 30.0;

    if (use_camera) {
        if (!tav_pose::MvCamera::sdk_available()) {
            tools::logger()->error("MVSDK not enabled in this build and no --video specified.");
            return 1;
        }
        mv_cam = std::make_unique<tav_pose::MvCamera>();
        mv_cam->open(exposure_us, req_w, req_h);
    } else {
        video_cap.open(video_path);
        if (!video_cap.isOpened()) {
            tools::logger()->error("Failed to open video: {}", video_path);
            return 1;
        }
        stream_fps = video_cap.get(cv::CAP_PROP_FPS);
        if (!std::isfinite(stream_fps) || stream_fps <= 1.0) stream_fps = 30.0;
        if (!imu_path.empty()) {
            imu_stream.open(imu_path);
            has_imu = imu_stream.is_open();
        }
        if (start_index > 0) {
            video_cap.set(cv::CAP_PROP_POS_FRAMES, start_index);
            if (has_imu) {
                double t, w, x, y, z;
                for (int i = 0; i < start_index; ++i) imu_stream >> t >> w >> x >> y >> z;
            }
        }
    }

    tools::Plotter plotter;
    sp_new::PureM1ArmorDetector detector(config_path, false);
    if (m1_track) detector.set_tracking_enabled(true);

    sp_new::PureM1Solver solver(config_path);
    if (optimize_yaw) solver.set_use_optimize_yaw(true);

    sp_new::PureM1Tracker tracker(config_path, solver);
    auto_aim::Aimer aimer(config_path);
    auto_aim::Shooter shooter(config_path);

    std::unique_ptr<auto_aim::Planner> planner;
    if (use_planner) {
        planner = std::make_unique<auto_aim::Planner>(config_path);
    }

    tav_pose::TtlSerial serial;
    open_sp_ttl_serial(serial, serial_dev, serial_baud, use_camera);
    if (serial.is_open()) {
        serial.start_pid_tx_loop(pid_cfg);
        tools::logger()->info(
            "[Init] TTL PID TX loop: period={}ms ({:.0f}Hz) yaw=({},{},{}) pitch=({},{},{})",
            pid_cfg.period_ms, 1000.0 / pid_cfg.period_ms,
            pid_cfg.yaw.kp, pid_cfg.yaw.ki, pid_cfg.yaw.kd,
            pid_cfg.pitch.kp, pid_cfg.pitch.ki, pid_cfg.pitch.kd);
    }

    cv::VideoWriter writer;
    const auto t0 = std::chrono::steady_clock::now();
    cv::Mat frame, proc_frame;
    int cam_timeouts = 0;

    for (int frame_idx = use_camera ? 0 : start_index; !g_stop_requested; ++frame_idx) {
        if (!use_camera && end_index > 0 && frame_idx > end_index) break;

        tav_pose::MvResolutionInfo mv_res{};
        double t_sec = static_cast<double>(frame_idx) / stream_fps;
        Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
        std::chrono::steady_clock::time_point timestamp;
        std::chrono::steady_clock::time_point pose_timestamp;

        if (use_camera) {
            if (!mv_cam->grab(frame, 80, &mv_res) || frame.empty()) {
                cam_timeouts++;
                if (cam_timeouts % 20 == 1) {
                    tools::logger()->warn("[sp_ekf_test] Waiting for camera frames (timeouts={})", cam_timeouts);
                }
                continue;
            }
            timestamp = std::chrono::steady_clock::now();
            pose_timestamp = timestamp -
                             std::chrono::microseconds(static_cast<long long>(exposure_us * 0.5));
        } else {
            if (!video_cap.read(frame) || frame.empty()) break;
            if (has_imu) {
                double w, x, y, z;
                if (imu_stream >> t_sec >> w >> x >> y >> z) {
                    q = Eigen::Quaterniond(w, x, y, z).normalized();
                }
            }
            timestamp = t0 + std::chrono::microseconds(static_cast<long long>(t_sec * 1e6));
            pose_timestamp = std::chrono::steady_clock::now();
        }

        const tav_pose::CameraIntrinsics* active_K_ptr = nullptr;
        tav_pose::CameraIntrinsics scaled_K;
        if (use_camera) {
            if (downsample && (frame.cols != 448 || frame.rows != 336)) {
                cv::resize(frame, proc_frame, cv::Size(448, 336), 0.0, 0.0, cv::INTER_AREA);
            } else {
                proc_frame = frame;
            }
            scaled_K = scale_camera_intrinsics(detector.base_intrinsics(), mv_res, proc_frame.size());
            active_K_ptr = &scaled_K;
        } else {
            proc_frame = frame;
        }

        const auto loop_t0 = std::chrono::steady_clock::now();
        constexpr double kDeg2Rad = CV_PI / 180.0;
        constexpr double kRad2Deg = 180.0 / CV_PI;
        const tav_pose::GimbalFeedback fb = serial.latest_feedback();
        const tav_pose::GimbalFeedback fb_img = serial.feedback_at(pose_timestamp);
        if (!has_imu && fb_img.valid && std::isfinite(fb_img.yaw_deg) && std::isfinite(fb_img.pitch_deg)) {
            q = Eigen::Quaterniond(tools::rotation_matrix(
                Eigen::Vector3d(fb_img.yaw_deg * kDeg2Rad, fb_img.pitch_deg * kDeg2Rad, 0.0))).normalized();
        }
        solver.set_R_gimbal2world(q);

        if (detector.prior_enabled()) {
            detector.set_external_priors(tracker.predict_camera_priors(timestamp, active_K_ptr));
        }

        sp_new::BridgeDetectionStats st;
        auto armors = detector.detect(proc_frame, active_K_ptr, &st);
        const cv::Mat& vis_base = detector.undistorted_last().empty() ? proc_frame : detector.undistorted_last();
        auto targets = tracker.track(armors, timestamp, vis_base.size(), use_enemy_color, active_K_ptr);

        auto cmd = aimer.aim(targets, timestamp, bullet_speed, use_camera);
        const Eigen::Vector3d gimbal_pos = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);
        cmd.shoot = shooter.shoot(cmd, aimer, targets, gimbal_pos);

        auto_aim::Plan plan_out{false};
        const auto_aim::Plan* plan_ptr = nullptr;
        if (planner) {
            std::optional<auto_aim::Target> opt_t =
                targets.empty() ? std::nullopt : std::optional<auto_aim::Target>(targets.front());
            plan_out = planner->plan(opt_t, bullet_speed);
            plan_ptr = &plan_out;
        }

        bool tx_valid = false;
        double tx_dyaw_deg = 0.0;
        double tx_dpitch_deg = 0.0;
        const bool active_ctrl = (plan_ptr && plan_ptr->control) || cmd.control;
        tav_pose::SerialAimTarget aim_tgt;
        if (active_ctrl) {
            const double target_yaw_rad =
                (plan_ptr && plan_ptr->control) ? static_cast<double>(plan_ptr->yaw) : cmd.yaw;
            const double target_pitch_rad =
                (plan_ptr && plan_ptr->control) ? static_cast<double>(plan_ptr->pitch) : cmd.pitch;
            const double ref_yaw_rad = fb.valid ? (fb.yaw_deg * kDeg2Rad) : gimbal_pos[0];
            const double ref_pitch_rad = fb.valid ? (fb.pitch_deg * kDeg2Rad) : gimbal_pos[1];
            tx_dyaw_deg = tools::limit_rad(target_yaw_rad - ref_yaw_rad) * kRad2Deg;
            tx_dpitch_deg = (target_pitch_rad - ref_pitch_rad) * kRad2Deg;
            if (std::isfinite(tx_dyaw_deg) && std::isfinite(tx_dpitch_deg)) {
                tx_valid = true;
                aim_tgt.valid = true;
                aim_tgt.has_world_setpoint = (!has_imu);
                aim_tgt.world_yaw_deg = tools::limit_rad(target_yaw_rad) * kRad2Deg;
                aim_tgt.world_pitch_deg = target_pitch_rad * kRad2Deg;
                aim_tgt.fallback_dyaw_deg = tx_dyaw_deg;
                aim_tgt.fallback_dpitch_deg = tx_dpitch_deg;
                aim_tgt.update_time = std::chrono::steady_clock::now();
            }
        }
        if (serial.is_open()) {
            serial.update_aim_target(aim_tgt);
        }
        const tav_pose::SerialTxStatus txs = serial.latest_tx_status();

        const double loop_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - loop_t0).count();

        if (frame_idx % 30 == 0 || (!use_camera && !targets.empty() && frame_idx % 5 == 0)) {
            const double log_dy = (serial.is_open() && txs.tx_active) ? txs.cmd_dyaw_deg : tx_dyaw_deg;
            const double log_dp = (serial.is_open() && txs.tx_active) ? txs.cmd_dpitch_deg : tx_dpitch_deg;
            tools::logger()->info(
                "[f={}] trk={} det={:.1f}ms m1={:.1f}ms loop={:.1f}ms raw={} acc={} rej={} pri={} nis={:.2f} | TTL {:.0f}Hz TX={}({:+.2f},{:+.2f}) RX={}({:.2f},{:.2f}) pkts={}/{}",
                frame_idx, tracker.state(), st.det_ms, st.m1_ms, loop_ms,
                st.raw_yolo_count, st.m1_accepted_count, st.m1_rejected_count, st.m1_prior_used_count,
                targets.empty() ? 0.0 : targets.front().ekf().data.at("nis"),
                txs.tx_hz, (txs.tx_active || tx_valid) ? "ON" : "NO", log_dy, log_dp,
                fb.valid ? "ON" : "NO", fb.yaw_deg, fb.pitch_deg,
                txs.tx_packets, fb.rx_packets);
        }

        if (!no_show || !out_path.empty()) {
            cv::Mat canvas = vis_base.clone();
            sp_new::draw_and_plot_ekf(canvas, frame_idx, loop_ms, st, armors, targets,
                                      cmd, plan_ptr, q, detector, solver, tracker, aimer,
                                      active_K_ptr, &plotter);
            if (tx_valid || txs.tx_active || fb.valid || serial.is_open()) {
                char ttl_hud[224];
                const double show_dy = (serial.is_open() && txs.tx_active) ? txs.cmd_dyaw_deg : tx_dyaw_deg;
                const double show_dp = (serial.is_open() && txs.tx_active) ? txs.cmd_dpitch_deg : tx_dpitch_deg;
                const bool show_tx = (serial.is_open() && txs.tx_active) || (!serial.is_open() && tx_valid);
                if (show_tx && fb.valid) {
                    std::snprintf(ttl_hud, sizeof(ttl_hud),
                                  "TTL %s(%.0fHz): TX [r %+.2f %+.2f #] | RX (%.2f, %.2f)*",
                                  serial.is_open() ? "PID" : "SIM", serial.is_open() ? txs.tx_hz : 0.0,
                                  show_dy, show_dp, fb.yaw_deg, fb.pitch_deg);
                } else if (show_tx) {
                    std::snprintf(ttl_hud, sizeof(ttl_hud),
                                  "TTL %s(%.0fHz): TX [r %+.2f %+.2f #] | RX (none)",
                                  serial.is_open() ? "PID" : "SIM", serial.is_open() ? txs.tx_hz : 0.0,
                                  show_dy, show_dp);
                } else if (fb.valid) {
                    std::snprintf(ttl_hud, sizeof(ttl_hud),
                                  "TTL %s(%.0fHz): TX (no target) | RX (%.2f, %.2f)*",
                                  serial.is_open() ? "PID" : "SIM", serial.is_open() ? txs.tx_hz : 0.0,
                                  fb.yaw_deg, fb.pitch_deg);
                } else {
                    std::snprintf(ttl_hud, sizeof(ttl_hud), "TTL PID(%.0fHz): waiting target / RX *",
                                  txs.tx_hz);
                }
                const int ttl_y = (plan_ptr && plan_ptr->control) ? 88 : (targets.empty() ? 44 : 66);
                cv::putText(canvas, ttl_hud, cv::Point(8, ttl_y), cv::FONT_HERSHEY_SIMPLEX,
                            0.50, cv::Scalar(0, 220, 255), 1, cv::LINE_AA);
            }
            if (!out_path.empty()) {
                if (!writer.isOpened()) {
                    writer.open(out_path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), stream_fps, canvas.size());
                }
                if (writer.isOpened()) writer.write(canvas);
            }
            if (!no_show) {
                cv::Mat disp;
                if (canvas.cols > 960) cv::resize(canvas, disp, {}, 0.5, 0.5);
                else disp = canvas;
                cv::imshow("sp_ekf_test", disp);
                const int k = cv::waitKey(1);
                if (k == 'q' || k == 27) break;
            }
        }
    }

    serial.close();
    if (mv_cam) mv_cam->close();
    if (writer.isOpened()) writer.release();
    return 0;
}

