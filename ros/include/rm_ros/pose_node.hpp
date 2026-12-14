/*
================================================================================
 文件名：pose_node.hpp
 功 能：[Node 3 - SRP] Pure-M1 6DoF 稀疏边缘位姿解算节点
 职 责
 1. 加载 3D 字符轮廓模板 `assets/templates.csv` 与可选 64x64 `RoiCornerPrior`。
 2. 接收 `ImageFrameMsg` + `DetectionArrayMsg`，执行 Pure-M1 6DoF 位姿求解、
 几何门控与短时帧间先验连续性约束。
 3. 当 ENABLE_THREAD_OPT=1 且单帧多目标时，使用多线程并发解算，仅输出 `PoseArrayMsg`。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/sparse_edge_pose.hpp"

#include <memory>
#include <string>
#include <vector>

namespace rm::ros {

class PoseNode final : public tools::node::INode {
public:
    explicit PoseNode(tools::cfg::RuntimeConfig cfg);
    ~PoseNode() override { shutdown(); }

    std::string name() const override { return "PoseNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

 /// 供 DetectorNode 获取模板类别名称表
    std::vector<std::string> template_class_names() const;
    const std::vector<tav_pose::CharTemplate>& templates() const noexcept { return templates_; }

 /// 接收图像与 2D 检测框，解算全部 6DoF 位姿并输出 PoseArrayMsg
    PoseArrayMsg process(const ImageFrameMsg& frame, const DetectionArrayMsg& dets);

    std::string corner_backend_summary() const;

private:
    struct CachedPrior {
        int cls_id = -1;
        cv::Point2f center{0.0f, 0.0f};
        cv::Vec3d rvec{0.0, 0.0, 0.0};
        cv::Vec3d tvec{0.0, 0.0, 0.0};
        int age_frames = 0;
    };

    bool lookup_cached_prior(int cls_id, const cv::Rect2f& box, tav_pose::PosePrior& out) const;
    bool passes_gate(const tav_pose::PoseResult& pose) const noexcept;

    tools::cfg::RuntimeConfig cfg_;
    std::vector<tav_pose::CharTemplate> templates_;
    std::unique_ptr<tav_pose::RoiCornerPrior> corner_prior_;
    std::vector<CachedPrior> cached_priors_;
    bool ready_ = false;
};

}  // namespace rm {
namespace ros

