/*
================================================================================
 文件名：camera_node.hpp
 功 能：[Node 1 - SRP] 摄像头采集与预处理节点
 职 责
 1. 统一封装 MindVision 工业相机、离线视频、单张图片三种输入源。
 2. 负责等比降采样、去畸变缓存映射及动态内参缩放。
 3. 仅输出标准 `ImageFrameMsg`，完全不涉及检测、位姿或串口逻辑。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/mv_camera.hpp"

#include <opencv2/videoio.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace rm::ros {

class CameraNode final : public tools::node::INode {
public:
    explicit CameraNode(tools::cfg::CameraConfig cfg);
    ~CameraNode() override { shutdown(); }

    std::string name() const override { return "CameraNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

 /// 采集并预处理下一帧，填充标准 ImageFrameMsg
    bool grab_frame(ImageFrameMsg& out);

    double stream_fps() const noexcept { return stream_fps_; }
    const tav_pose::CameraIntrinsics& base_intrinsics() const noexcept { return base_K_; }

private:
    tav_pose::CameraIntrinsics scale_intrinsics(const tav_pose::MvResolutionInfo& mv_res,
                                                const cv::Size& proc_size) const;
    void apply_undistort(const cv::Mat& src,
                         const tav_pose::CameraIntrinsics& K,
                         cv::Mat& dst);

    tools::cfg::CameraConfig cfg_;
    tav_pose::CameraIntrinsics base_K_;

    std::unique_ptr<tav_pose::MvCamera> mv_cam_;
    cv::VideoCapture video_cap_;
    cv::Mat static_image_;
    bool image_emitted_ = false;

    cv::Size cached_map_size_{0, 0};
    double cached_fx_ = 0.0;
    double cached_fy_ = 0.0;
    double cached_cx_ = 0.0;
    double cached_cy_ = 0.0;
    cv::Mat map1_, map2_;

    double stream_fps_ = 60.0;
    uint64_t seq_ = 0;
    int timeout_count_ = 0;
    bool ready_ = false;
};

}  // namespace rm {
namespace ros

