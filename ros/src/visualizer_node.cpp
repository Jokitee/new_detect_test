#include "rm_ros/visualizer_node.hpp"
#include "tools/log.hpp"
#include "tav_pose/sparse_edge_pose.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstdlib>

namespace rm::ros {

VisualizerNode::VisualizerNode(tools::cfg::RuntimeConfig cfg, double fps)
    : cfg_(std::move(cfg)), fps_(fps > 1.0 ? fps : 30.0) {}

bool VisualizerNode::init() {
    ready_ = true;
    record_enabled_ = (cfg_.enable_record != 0) && !cfg_.output_path.empty();

#if RM_CFG_ENABLE_VISUALIZER_WINDOW
    show_window_ = (cfg_.enable_window != 0);
#ifdef __linux__
    if (show_window_) {
        const char* disp = std::getenv("DISPLAY");
        const char* wayland = std::getenv("WAYLAND_DISPLAY");
        if ((!disp || !*disp) && (!wayland || !*wayland)) {
            RM_WARN("VisualizerNode",
                       "No DISPLAY/WAYLAND_DISPLAY detected; auto-disabling GUI window");
            show_window_ = false;
        }
    }
#endif
#else
    show_window_ = false;
#endif
    return true;
}

void VisualizerNode::shutdown() {
    if (writer_.isOpened()) {
        writer_.release();
    }
    if (show_window_) {
        try {
            cv::destroyAllWindows();
        } catch (...) {
        }
    }
    ready_ = false;
}

void VisualizerNode::overlay_serial_hud(cv::Mat& canvas,
                                        const AimCommandMsg& cmd,
                                        const tav_pose::GimbalFeedback& fb,
                                        const tav_pose::SerialTxStatus& txs,
                                        bool serial_open,
                                        int y_pos) const {
    char hud[256];
    const double show_dy = (serial_open && txs.tx_active) ? txs.cmd_dyaw_deg : cmd.delta_yaw_deg;
    const double show_dp = (serial_open && txs.tx_active) ? txs.cmd_dpitch_deg : cmd.delta_pitch_deg;
    const bool show_tx = (serial_open && txs.tx_active) || (!serial_open && cmd.valid);

    if (show_tx && fb.valid) {
        std::snprintf(hud, sizeof(hud),
                      "TTL %s(%.0fHz): TX [r %+.2f %+.2f #] | RX (%.2f, %.2f)*",
                      serial_open ? "PID" : "SIM", serial_open ? txs.tx_hz : 0.0,
                      show_dy, show_dp, fb.yaw_deg, fb.pitch_deg);
    } else if (show_tx) {
        std::snprintf(hud, sizeof(hud),
                      "TTL %s(%.0fHz): TX [r %+.2f %+.2f #] | RX (none)",
                      serial_open ? "PID" : "SIM", serial_open ? txs.tx_hz : 0.0,
                      show_dy, show_dp);
    } else if (fb.valid) {
        std::snprintf(hud, sizeof(hud),
                      "TTL %s(%.0fHz): TX (no target) | RX (%.2f, %.2f)*",
                      serial_open ? "PID" : "SIM", serial_open ? txs.tx_hz : 0.0,
                      fb.yaw_deg, fb.pitch_deg);
    } else {
        std::snprintf(hud, sizeof(hud), "TTL %s(%.0fHz): waiting target / RX *",
                      serial_open ? "PID" : "OFF", txs.tx_hz);
    }
    cv::putText(canvas, hud, cv::Point(8, y_pos), cv::FONT_HERSHEY_SIMPLEX,
                0.48, cv::Scalar(0, 220, 255), 1, cv::LINE_AA);
}

bool VisualizerNode::emit_canvas(const cv::Mat& canvas, bool is_static_image) {
    if (canvas.empty()) return true;

    if (record_enabled_) {
        if (is_static_image) {
            if (!cv::imwrite(cfg_.output_path, canvas)) {
                RM_WARN_DETAIL("VisualizerNode", "Failed to save output image", cfg_.output_path);
            }
        } else {
            if (!writer_.isOpened()) {
                if (!writer_.open(cfg_.output_path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                                  fps_, canvas.size())) {
                    RM_WARN_DETAIL("VisualizerNode", "Failed to open output VideoWriter",
                                      cfg_.output_path);
                    record_enabled_ = false;
                }
            }
            if (writer_.isOpened()) {
                writer_.write(canvas);
            }
        }
    }

    if (show_window_) {
        cv::Mat disp = canvas;
        if (canvas.cols > 960) {
            cv::resize(canvas, disp, {}, 0.5, 0.5);
        }
        cv::imshow("RM_Vision_Node", disp);
        const int key = cv::waitKey(is_static_image ? 0 : 1);
        if (key == 'q' || key == 27) {
            return false;
        }
    }
    return true;
}

bool VisualizerNode::render_traditional(const ImageFrameMsg& frame,
                                        const PoseArrayMsg& poses,
                                        const AimCommandMsg& cmd,
                                        const tav_pose::GimbalFeedback& fb,
                                        const tav_pose::SerialTxStatus& txs,
                                        bool serial_open,
                                        double loop_ms,
                                        const std::vector<tav_pose::CharTemplate>& templates) {
    if (!needs_canvas()) return true;

    const cv::Mat& base = frame.undistorted_bgr.empty() ? frame.bgr : frame.undistorted_bgr;
    cv::Mat canvas = base.clone();

    for (const auto& item : poses.items) {
        const cv::Scalar col = item.passed_gate ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 128, 255);
        cv::rectangle(canvas, item.det.box, col, 1, cv::LINE_AA);

        if (item.pose.valid && item.det.cls_id >= 0 &&
            item.det.cls_id < static_cast<int>(templates.size())) {
            const auto pts = tav_pose::SparseEdgePoseSolver::project_points(
                templates[static_cast<size_t>(item.det.cls_id)],
                item.pose.rvec, item.pose.tvec, frame.active_K);
            for (const auto& p : pts) {
                cv::circle(canvas,
                           cv::Point(static_cast<int>(std::round(p.x)),
                                     static_cast<int>(std::round(p.y))),
                           1, cv::Scalar(255, 220, 0), -1, cv::LINE_AA);
            }
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "#%s z=%.2fm y=%.1f ef=%.2f",
                          item.det.cls_name.c_str(),
                          item.pose.tvec[2] * 1e-3,
                          item.pose.euler_yxz_deg[0],
                          item.pose.edge_frac);
            cv::putText(canvas, lbl,
                        cv::Point(static_cast<int>(item.det.box.x),
                                  std::max(14, static_cast<int>(item.det.box.y) - 4)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv::LINE_AA);
        }
    }

    char top_hud[192];
    std::snprintf(top_hud, sizeof(top_hud),
                  "[TRADITIONAL] f=%llu loop=%.1fms acc=%d rej=%d pri=%d",
                  static_cast<unsigned long long>(frame.seq), loop_ms,
                  poses.accepted_count, poses.rejected_count, poses.prior_used_count);
    cv::putText(canvas, top_hud, cv::Point(8, 20), cv::FONT_HERSHEY_SIMPLEX,
                0.50, cv::Scalar(80, 255, 80), 1, cv::LINE_AA);

    overlay_serial_hud(canvas, cmd, fb, txs, serial_open, 42);
    return emit_canvas(canvas, !frame.from_camera && frame.seq == 1 && cfg_.output_max_frames == 1);
}

bool VisualizerNode::render_observer_canvas(cv::Mat& canvas,
                                            const AimCommandMsg& cmd,
                                            const tav_pose::GimbalFeedback& fb,
                                            const tav_pose::SerialTxStatus& txs,
                                            bool serial_open) {
    if (!needs_canvas() || canvas.empty()) return true;
    const int y_pos = (cmd.tracker_state == "lost") ? 44 : 68;
    overlay_serial_hud(canvas, cmd, fb, txs, serial_open, y_pos);
    return emit_canvas(canvas, false);
}

}  // namespace rm {
namespace ros
