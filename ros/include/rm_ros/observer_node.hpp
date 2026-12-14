/*
================================================================================
  文件名：observer_node.hpp
  功  能：Node 4 整车状态估计与预测瞄准节点
================================================================================
*/

#pragma once

#if RM_CFG_ENABLE_VEHICLE_OBSERVER

#ifndef RM_CFG_ENABLE_TINYMPC_PLANNER
#define RM_CFG_ENABLE_TINYMPC_PLANNER 0
#endif
#ifndef RM_CFG_ENABLE_UDP_PLOTTER
#define RM_CFG_ENABLE_UDP_PLOTTER 0
#endif

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/ttl_serial.hpp"

#include "observer/m1_tracker.hpp"
#include "observer/pure_m1_bridge.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/shooter.hpp"
#if RM_CFG_ENABLE_TINYMPC_PLANNER
#include "tasks/auto_aim/planner/planner.hpp"
#endif
#if RM_CFG_ENABLE_UDP_PLOTTER
#include "tools/plotter.hpp"
#endif

#include <memory>
#include <string>

namespace rm::ros {

struct ObserverStepResult {
    AimCommandMsg aim_cmd;
    sp_new::BridgeDetectionStats det_stats;
    double loop_ms = 0.0;
    cv::Mat debug_canvas;
};

class ObserverNode final : public tools::node::INode {
public:
    ObserverNode(tools::cfg::CameraConfig cam_cfg, tools::cfg::RuntimeConfig rt_cfg);
    ~ObserverNode() override { shutdown(); }

    std::string name() const override { return "ObserverNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

    ObserverStepResult process(const ImageFrameMsg& frame,
                               const tav_pose::GimbalFeedback& fb_latest,
                               const tav_pose::GimbalFeedback& fb_at_exposure,
                               bool render_debug_canvas);

private:
    tools::cfg::CameraConfig cam_cfg_;
    tools::cfg::RuntimeConfig rt_cfg_;
    std::string compat_yaml_path_;

    std::unique_ptr<sp_new::PureM1ArmorDetector> detector_;
    std::unique_ptr<sp_new::PureM1Solver> solver_;
    std::unique_ptr<sp_new::PureM1Tracker> tracker_;
    std::unique_ptr<auto_aim::Aimer> aimer_;
    std::unique_ptr<auto_aim::Shooter> shooter_;
#if RM_CFG_ENABLE_TINYMPC_PLANNER
    std::unique_ptr<auto_aim::Planner> planner_;
#endif
#if RM_CFG_ENABLE_UDP_PLOTTER
    std::unique_ptr<tools::Plotter> plotter_;
#endif
    bool ready_ = false;
};

}  // namespace rm {
namespace ros

#endif  // RM_CFG_ENABLE_VEHICLE_OBSERVER
