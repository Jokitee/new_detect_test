/*
================================================================================
 文件名：detector_node.hpp
 功 能：[Node 2 - SRP] 目标检测节点
 职 责
 1. 加载模板类别列表与检测 ONNX 网络。
 2. 接收 `ImageFrameMsg`，仅负责输出 2D 装甲板检测框 `DetectionArrayMsg`。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/yolo_detector.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rm::ros {

class DetectorNode final : public tools::node::INode {
public:
    DetectorNode(tools::cfg::RuntimeConfig cfg, std::vector<std::string> class_names);
    ~DetectorNode() override { shutdown(); }

    std::string name() const override { return "DetectorNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

 /// 对标准图像帧执行检测，输出 DetectionArrayMsg
    DetectionArrayMsg process(const ImageFrameMsg& frame) const;

    std::string backend_summary() const;

private:
    tools::cfg::RuntimeConfig cfg_;
    std::vector<std::string> class_names_;
    std::unique_ptr<tav_pose::YoloDetector> detector_;
    bool ready_ = false;
};

}  // namespace rm {
namespace ros

