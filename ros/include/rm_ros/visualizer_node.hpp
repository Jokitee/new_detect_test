/*
================================================================================
 文件名：visualizer_node.hpp
 功 能：[Node 6 - SRP] 实时可视化 HUD 渲染与视频/图像录屏节点
 职 责
 1. 负责在传统模式与车体估计模式下叠加统一 HUD 信息、TTL 串口状态与帧率耗时。
 2. 负责桌面窗口显示
 以及可选 VideoWriter / 静态图片保存。
 3. 完全不参与任何算法计算或控制决策。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/ttl_serial.hpp"

#include <opencv2/videoio.hpp>

#include <string>

#ifndef RM_CFG_ENABLE_VISUALIZER_WINDOW
#define RM_CFG_ENABLE_VISUALIZER_WINDOW 1
#endif

namespace rm::ros {

class VisualizerNode final : public tools::node::INode {
public:
    VisualizerNode(tools::cfg::RuntimeConfig cfg, double fps);
    ~VisualizerNode() override { shutdown(); }

    std::string name() const override { return "VisualizerNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

 /// 传统模式渲染并显示/录屏；返回 false 表示用户按下 ESC / q 请求退出
    bool render_traditional(const ImageFrameMsg& frame,
                            const PoseArrayMsg& poses,
                            const AimCommandMsg& cmd,
                            const tav_pose::GimbalFeedback& fb,
                            const tav_pose::SerialTxStatus& txs,
                            bool serial_open,
                            double loop_ms,
                            const std::vector<tav_pose::CharTemplate>& templates);

 /// 车体估计模式显示/录屏；返回 false 表示请求退出
    bool render_observer_canvas(cv::Mat& canvas,
                                const AimCommandMsg& cmd,
                                const tav_pose::GimbalFeedback& fb,
                                const tav_pose::SerialTxStatus& txs,
                                bool serial_open);

    bool needs_canvas() const noexcept { return show_window_ || record_enabled_; }

private:
    bool emit_canvas(const cv::Mat& canvas, bool is_static_image);
    void overlay_serial_hud(cv::Mat& canvas,
                            const AimCommandMsg& cmd,
                            const tav_pose::GimbalFeedback& fb,
                            const tav_pose::SerialTxStatus& txs,
                            bool serial_open,
                            int y_pos) const;

    tools::cfg::RuntimeConfig cfg_;
    double fps_ = 60.0;
    bool show_window_ = false;
    bool record_enabled_ = false;
    cv::VideoWriter writer_;
    bool ready_ = false;
};

}  // namespace rm {
namespace ros

