#include "rm_ros/camera_node.hpp"
#include "tools/log.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <exception>

namespace rm::ros {

CameraNode::CameraNode(tools::cfg::CameraConfig cfg) : cfg_(std::move(cfg)) {
    base_K_ = cfg_.to_base_intrinsics();
}

bool CameraNode::init() {
    ready_ = false;
    seq_ = 0;
    timeout_count_ = 0;
    image_emitted_ = false;

    if (cfg_.input_mode == 0) {
        if (!tav_pose::MvCamera::sdk_available()) {
            RM_ERR("CameraNode", "MindVision SDK disabled at build time (ENABLE_MVSDK=0)");
            return false;
        }
        try {
            mv_cam_ = std::make_unique<tav_pose::MvCamera>();
            mv_cam_->open(cfg_.exposure_us, cfg_.cam_width, cfg_.cam_height);
            stream_fps_ = (cfg_.target_fps > 0.0) ? cfg_.target_fps : 60.0;
            ready_ = true;
            return true;
        } catch (const std::exception& e) {
            RM_ERR_DETAIL("CameraNode", "Failed to open MindVision camera device", e.what());
            mv_cam_.reset();
            return false;
        }
    }

    if (cfg_.input_mode == 1) {
        const std::string vpath = tools::cfg::Loader::resolve_project_path(cfg_.video_path);
        if (vpath.empty() || !video_cap_.open(vpath)) {
            RM_ERR_DETAIL("CameraNode", "Failed to open offline video stream", vpath);
            return false;
        }
        const double src_fps = video_cap_.get(cv::CAP_PROP_FPS);
        stream_fps_ = (cfg_.target_fps > 0.0) ? cfg_.target_fps : (src_fps > 1.0 ? src_fps : 30.0);
        ready_ = true;
        return true;
    }

    if (cfg_.input_mode == 2) {
        const std::string ipath = tools::cfg::Loader::resolve_project_path(cfg_.image_path);
        static_image_ = cv::imread(ipath, cv::IMREAD_COLOR);
        if (static_image_.empty()) {
            RM_ERR_DETAIL("CameraNode", "Failed to load static input image", ipath);
            return false;
        }
        stream_fps_ = 30.0;
        ready_ = true;
        return true;
    }

    RM_ERR_DETAIL("CameraNode", "Unsupported input_mode in camera_config.yaml",
                  std::to_string(cfg_.input_mode));
    return false;
}

void CameraNode::shutdown() {
    if (mv_cam_) {
        mv_cam_->close();
        mv_cam_.reset();
    }
    if (video_cap_.isOpened()) {
        video_cap_.release();
    }
    ready_ = false;
}

tav_pose::CameraIntrinsics CameraNode::scale_intrinsics(const tav_pose::MvResolutionInfo& mv_res,
                                                        const cv::Size& proc_size) const {
    tav_pose::CameraIntrinsics K = base_K_;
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
    } else if (proc_size.width > 0 && proc_size.height > 0) {
 // 离线视频/图片按 1280x1024 标定基准等比缩放内参
        const double sx = static_cast<double>(proc_size.width) / 1280.0;
        const double sy = static_cast<double>(proc_size.height) / 1024.0;
        if (proc_size.width != 1280 || proc_size.height != 1024) {
            K.fx *= sx;
            K.fy *= sy;
            K.cx *= sx;
            K.cy *= sy;
        }
    }
    return K;
}

void CameraNode::apply_undistort(const cv::Mat& src,
                                 const tav_pose::CameraIntrinsics& K,
                                 cv::Mat& dst) {
    if (cfg_.enable_undistort == 0) {
        dst = src;
        return;
    }
    const bool need_rebuild =
        map1_.empty() || cached_map_size_ != src.size() ||
        std::abs(cached_fx_ - K.fx) > 1e-3 || std::abs(cached_fy_ - K.fy) > 1e-3 ||
        std::abs(cached_cx_ - K.cx) > 1e-3 || std::abs(cached_cy_ - K.cy) > 1e-3;

    if (need_rebuild) {
        const cv::Mat K_mat = (cv::Mat_<double>(3, 3) <<
            K.fx, 0.0, K.cx,
            0.0, K.fy, K.cy,
            0.0, 0.0, 1.0);
        const cv::Mat D_mat = (cv::Mat_<double>(1, 5) << K.k1, K.k2, K.p1, K.p2, K.k3);
        cv::initUndistortRectifyMap(K_mat, D_mat, cv::Mat(), K_mat, src.size(), CV_16SC2, map1_, map2_);
        cached_map_size_ = src.size();
        cached_fx_ = K.fx;
        cached_fy_ = K.fy;
        cached_cx_ = K.cx;
        cached_cy_ = K.cy;
    }
    cv::remap(src, dst, map1_, map2_, cv::INTER_LINEAR);
}

bool CameraNode::grab_frame(ImageFrameMsg& out) {
    out = ImageFrameMsg{};
    if (!ready_) {
        RM_WARN_THROTTLED("CameraNode", "Grab requested while node is not initialized", 3000);
        return false;
    }

    cv::Mat raw;
    tav_pose::MvResolutionInfo mv_res{};

    if (cfg_.input_mode == 0) {
        if (!mv_cam_->grab(raw, cfg_.grab_timeout_ms, &mv_res) || raw.empty()) {
            ++timeout_count_;
            RM_WARN_THROTTLED_DETAIL("CameraNode", "Camera frame grab timeout", 2000,
                                        "timeouts=" + std::to_string(timeout_count_));
            return false;
        }
        out.from_camera = true;
        out.stamp = std::chrono::steady_clock::now();
        out.exposure_mid_stamp =
            out.stamp - std::chrono::microseconds(static_cast<long long>(cfg_.exposure_us * 0.5));
    } else if (cfg_.input_mode == 1) {
        if (!video_cap_.read(raw) || raw.empty()) {
            out.eof = true;
            return false;
        }
        out.from_camera = false;
        out.stamp = std::chrono::steady_clock::now();
        out.exposure_mid_stamp = out.stamp;
    } else {
        if (image_emitted_) {
            out.eof = true;
            return false;
        }
        raw = static_image_.clone();
        image_emitted_ = true;
        out.from_camera = false;
        out.stamp = std::chrono::steady_clock::now();
        out.exposure_mid_stamp = out.stamp;
    }

    if (out.from_camera && cfg_.enable_downsample != 0 &&
        cfg_.stream_width > 0 && cfg_.stream_height > 0 &&
        (raw.cols != cfg_.stream_width || raw.rows != cfg_.stream_height)) {
        cv::resize(raw, out.bgr, cv::Size(cfg_.stream_width, cfg_.stream_height), 0.0, 0.0, cv::INTER_AREA);
    } else {
        out.bgr = std::move(raw);
    }

    out.mv_res = mv_res;
    out.active_K = scale_intrinsics(mv_res, out.bgr.size());
    apply_undistort(out.bgr, out.active_K, out.undistorted_bgr);
    out.seq = ++seq_;
    return true;
}

}  // namespace rm {
namespace ros

