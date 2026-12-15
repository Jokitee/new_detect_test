#include "rm_ros/detector_node.hpp"
#include "tools/sched.hpp"
#include "tools/log.hpp"

#include <chrono>
#include <exception>
#include <filesystem>

namespace fs = std::filesystem;

namespace rm::ros {

DetectorNode::DetectorNode(tools::cfg::RuntimeConfig cfg, std::vector<std::string> class_names)
    : cfg_(std::move(cfg)), class_names_(std::move(class_names)) {}

bool DetectorNode::init() {
    ready_ = false;
    const std::string model_path = tools::cfg::Loader::resolve_project_path(cfg_.det_model_path);
    if (!fs::exists(model_path)) {
        RM_ERR_DETAIL("DetectorNode", "ONNX detection model file not found", model_path);
        return false;
    }
    if (class_names_.empty()) {
        RM_WARN("DetectorNode", "Empty class name list; fallback to default armor classes");
        class_names_ = {"1", "2", "3", "4", "5", "B", "G", "O"};
    }

    try {
        const tav_pose::GpuMode gpu_mode = tools::sched::Manager::resolve_gpu_mode(cfg_.scheduler);
        const tav_pose::DetInputMode input_mode =
            (cfg_.det_use_joint_edge != 0)
                ? tav_pose::DetInputMode::JointEdge
                : (cfg_.det_use_gray != 0 ? tav_pose::DetInputMode::Gray3 : tav_pose::DetInputMode::Bgr);
        detector_ = std::make_unique<tav_pose::YoloDetector>(
            model_path,
            class_names_,
            cfg_.det_width,
            cfg_.det_height,
            cfg_.det_conf_thresh,
            cfg_.det_nms_thresh,
            input_mode,
            gpu_mode);
        ready_ = true;
        return true;
    } catch (const std::exception& e) {
        RM_ERR_DETAIL("DetectorNode", "Failed to initialize YoloDetector ONNX runtime", e.what());
        detector_.reset();
        return false;
    }
}

void DetectorNode::shutdown() {
    detector_.reset();
    ready_ = false;
}

DetectionArrayMsg DetectorNode::process(const ImageFrameMsg& frame) const {
    DetectionArrayMsg msg;
    msg.seq = frame.seq;
    msg.stamp = frame.stamp;

    if (!ready_ || !detector_) {
        RM_WARN_THROTTLED("DetectorNode", "Inference skipped because node is not initialized", 3000);
        return msg;
    }
    const cv::Mat& img = frame.undistorted_bgr.empty() ? frame.bgr : frame.undistorted_bgr;
    if (img.empty()) {
        RM_WARN_THROTTLED("DetectorNode", "Empty input image received", 2000);
        return msg;
    }

    const auto t0 = std::chrono::steady_clock::now();
    msg.detections = detector_->detect(img);
    msg.det_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    return msg;
}

std::string DetectorNode::backend_summary() const {
    return detector_ ? detector_->backend_status().summary : "uninitialized";
}

}  // namespace rm {
namespace ros

