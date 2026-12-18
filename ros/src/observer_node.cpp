#if RM_CFG_ENABLE_VEHICLE_OBSERVER

#include "rm_ros/observer_node.hpp"
#include "tools/log.hpp"

#include "observer/vis_helper.hpp"
#include "tools/math_tools.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <exception>
#include <optional>

namespace rm::ros {

ObserverNode::ObserverNode(tools::cfg::CameraConfig cam_cfg, tools::cfg::RuntimeConfig rt_cfg)
    : cam_cfg_(std::move(cam_cfg)), rt_cfg_(std::move(rt_cfg)) {}

bool ObserverNode::init() {
    ready_ = false;
    compat_yaml_path_ = tools::cfg::Loader::export_sp_compat_yaml(cam_cfg_, rt_cfg_);
    if (compat_yaml_path_.empty()) {
        RM_ERR("ObserverNode", "Failed to generate merged compatibility YAML");
        return false;
    }

    try {
        detector_ = std::make_unique<sp_new::PureM1ArmorDetector>(compat_yaml_path_, false);
        solver_ = std::make_unique<sp_new::PureM1Solver>(compat_yaml_path_);
        tracker_ = std::make_unique<sp_new::PureM1Tracker>(compat_yaml_path_, *solver_);
        aimer_ = std::make_unique<auto_aim::Aimer>(compat_yaml_path_);
        shooter_ = std::make_unique<auto_aim::Shooter>(compat_yaml_path_);
#if RM_CFG_ENABLE_UDP_PLOTTER
        plotter_ = std::make_unique<tools::Plotter>();
#endif

#if RM_CFG_ENABLE_G5_IMM_UKF
        tracker_->set_use_imm_ukf(rt_cfg_.use_g5_imm_ukf != 0);
#else
        tracker_->set_use_imm_ukf(false);
#endif
        solver_->set_use_optimize_yaw(rt_cfg_.use_optimize_yaw != 0);

#if RM_CFG_ENABLE_TINYMPC_PLANNER
        if (rt_cfg_.enable_tinympc_planner != 0) {
            planner_ = std::make_unique<auto_aim::Planner>(compat_yaml_path_);
        }
#endif
        ready_ = true;
        return true;
    } catch (const std::exception& e) {
        RM_ERR_DETAIL("ObserverNode", "Failed to initialize vehicle observer pipeline", e.what());
        shutdown();
        return false;
    }
}

void ObserverNode::shutdown() {
#if RM_CFG_ENABLE_TINYMPC_PLANNER
    planner_.reset();
#endif
#if RM_CFG_ENABLE_UDP_PLOTTER
    plotter_.reset();
#endif
    shooter_.reset();
    aimer_.reset();
    tracker_.reset();
    solver_.reset();
    detector_.reset();
    ready_ = false;
}

ObserverStepResult ObserverNode::process(const ImageFrameMsg& frame,
                                         const tav_pose::GimbalFeedback& fb_latest,
                                         const tav_pose::GimbalFeedback& fb_at_exposure,
                                         bool render_debug_canvas) {
    ObserverStepResult res;
    res.aim_cmd.seq = frame.seq;
    res.aim_cmd.stamp = frame.stamp;
#if RM_CFG_ENABLE_G5_IMM_UKF
    res.aim_cmd.observer_tag = (rt_cfg_.use_g5_imm_ukf != 0) ? "G5_IMM_UKF" : "SP25_EKF";
#else
    res.aim_cmd.observer_tag = "SP25_EKF";
#endif

    if (!ready_) {
        RM_WARN_THROTTLED("ObserverNode", "Update skipped because node is not initialized", 3000);
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
    constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

    // 1. 曝光中点姿态同步
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();
    if (fb_at_exposure.valid &&
        std::isfinite(fb_at_exposure.yaw_deg) &&
        std::isfinite(fb_at_exposure.pitch_deg)) {
        q = Eigen::Quaterniond(tools::rotation_matrix(
            Eigen::Vector3d(fb_at_exposure.yaw_deg * kDeg2Rad,
                            fb_at_exposure.pitch_deg * kDeg2Rad,
                            0.0))).normalized();
    }
    solver_->set_R_gimbal2world(q);
    detector_->set_R_gimbal2world(solver_->R_gimbal2world());

    // 2. 时序位姿先验回投
    const tav_pose::CameraIntrinsics* active_K_ptr = &frame.active_K;
    if (detector_->prior_enabled()) {
        detector_->set_external_priors(tracker_->predict_camera_priors(frame.stamp, active_K_ptr));
    }

    // 3. 检测、Pure-M1 解算与整车跟踪
    auto armors = detector_->detect(frame.bgr, active_K_ptr, &res.det_stats);
    const cv::Mat& vis_base =
        detector_->undistorted_last().empty() ? frame.bgr : detector_->undistorted_last();
    const bool use_enemy_color = (rt_cfg_.color_mode != "off");
    auto targets = tracker_->track(armors, frame.stamp, vis_base.size(), use_enemy_color, active_K_ptr);

    // 4. 弹道瞄准、射击决策与可选 TinyMPC 规划
    const double bullet_speed = (rt_cfg_.bullet_speed > 1.0) ? rt_cfg_.bullet_speed : 25.0;
    auto cmd = aimer_->aim(targets, frame.stamp, bullet_speed, frame.from_camera);
    const Eigen::Vector3d gimbal_pos = tools::eulers(solver_->R_gimbal2world(), 2, 1, 0);
    cmd.shoot = shooter_->shoot(cmd, *aimer_, targets, gimbal_pos);

#if RM_CFG_ENABLE_TINYMPC_PLANNER
    auto_aim::Plan plan_out{false};
    const auto_aim::Plan* plan_ptr = nullptr;
    if (planner_) {
        std::optional<auto_aim::Target> opt_t =
            targets.empty() ? std::nullopt : std::optional<auto_aim::Target>(targets.front());
        plan_out = planner_->plan(opt_t, bullet_speed);
        plan_ptr = &plan_out;
    }
    const bool active_ctrl = (plan_ptr && plan_ptr->control) || cmd.control;
    const double target_yaw_rad =
        (plan_ptr && plan_ptr->control) ? static_cast<double>(plan_ptr->yaw) : cmd.yaw;
    const double target_pitch_rad =
        (plan_ptr && plan_ptr->control) ? static_cast<double>(plan_ptr->pitch) : cmd.pitch;
#else
    const void* plan_ptr = nullptr;
    const bool active_ctrl = cmd.control;
    const double target_yaw_rad = cmd.yaw;
    const double target_pitch_rad = cmd.pitch;
#endif

    res.aim_cmd.tracker_state = tracker_->state();
    if (!targets.empty()) {
        const auto& ekf_data = targets.front().ekf().data;
        auto it_nis = ekf_data.find("nis");
        if (it_nis != ekf_data.end()) res.aim_cmd.nis = it_nis->second;
        const Eigen::VectorXd x = targets.front().ekf_x();
        if (x.size() >= 6) {
            res.aim_cmd.target_dist_m = std::sqrt(x[0] * x[0] + x[2] * x[2] + x[4] * x[4]);
        }
    }

    if (active_ctrl) {
        const double ref_yaw_rad = fb_latest.valid ? (fb_latest.yaw_deg * kDeg2Rad) : gimbal_pos[0];
        const double ref_pitch_rad =
            fb_latest.valid ? (fb_latest.pitch_deg * kDeg2Rad) : gimbal_pos[1];
        const double dyaw_deg = tools::limit_rad(target_yaw_rad - ref_yaw_rad) * kRad2Deg;
        const double dpitch_deg = (target_pitch_rad - ref_pitch_rad) * kRad2Deg;

        if (std::isfinite(dyaw_deg) && std::isfinite(dpitch_deg)) {
            res.aim_cmd.valid = true;
            res.aim_cmd.shoot = cmd.shoot;
            res.aim_cmd.has_world_setpoint = true;
            res.aim_cmd.world_yaw_deg = tools::limit_rad(target_yaw_rad) * kRad2Deg;
            res.aim_cmd.world_pitch_deg = target_pitch_rad * kRad2Deg;
            res.aim_cmd.delta_yaw_deg = dyaw_deg;
            res.aim_cmd.delta_pitch_deg = dpitch_deg;
        } else {
            RM_WARN_THROTTLED("ObserverNode", "Non-finite observer aim command computed", 2000);
        }
    }

    res.loop_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();

    if (render_debug_canvas) {
        res.debug_canvas = vis_base.clone();
#if RM_CFG_ENABLE_UDP_PLOTTER
        tools::Plotter* plot_ptr = plotter_.get();
#else
        void* plot_ptr = nullptr;
#endif
        sp_new::draw_and_plot_ekf(
            res.debug_canvas, static_cast<int>(frame.seq), res.loop_ms,
            res.det_stats, armors, targets, cmd, plan_ptr, q,
            *detector_, *solver_, *tracker_, *aimer_, active_K_ptr, plot_ptr);
    }
    return res;
}

}  // namespace rm::ros

#endif  // RM_CFG_ENABLE_VEHICLE_OBSERVER
