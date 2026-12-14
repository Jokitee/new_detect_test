#include "pose_internal.hpp"

#include <stdexcept>

namespace tav_pose {
using namespace pose_detail;

namespace {
cv::Mat ensure_gray_u8(const cv::Mat& src) {
    if (src.channels() == 1 && src.depth() == CV_8U) return src;
    cv::Mat gray1;
    if (src.channels() == 3) {
        cv::cvtColor(src, gray1, cv::COLOR_BGR2GRAY);
        if (gray1.depth() != CV_8U) gray1.convertTo(gray1, CV_8U);
    } else {
        src.convertTo(gray1, CV_8U);
    }
    return gray1;
}


}  // namespace

RoiCornerPrior::RoiCornerPrior(const std::string& onnx_path, GpuMode gpu_mode) {
    net_ = cv::dnn::readNetFromONNX(onnx_path);
    if (net_.empty()) {
        throw std::runtime_error("Failed to load corner prior ONNX: " + onnx_path);
    }
    const auto cv_names = net_.getUnconnectedOutLayersNames();
    out_names_.assign(cv_names.begin(), cv_names.end());

    if (onnx_path.find("32x32") != std::string::npos) {
        roi_sz_ = 32;
    } else if (onnx_path.find("48x48") != std::string::npos) {
        roi_sz_ = 48;
    } else if (onnx_path.find("64x64") != std::string::npos) {
        roi_sz_ = 64;
    } else if (!out_names_.empty()) {
        roi_sz_ = 64;
        for (int cand : {64, 48, 32}) {
            try {
                cv::dnn::Net probe = cv::dnn::readNetFromONNX(onnx_path);
                probe.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
                probe.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
                const int dims[4] = {1, 1, cand, cand};
                cv::Mat dummy = cv::Mat::zeros(4, dims, CV_32F);
                probe.setInput(dummy);
                cv::Mat y = probe.forward(out_names_[0]);
                if (!y.empty() && y.total() >= 24) {
                    roi_sz_ = cand;
                    break;
                }
            } catch (...) {
            }
        }
    }
    backend_status_ = configure_dnn_backend(
        net_, onnx_path, out_names_, cv::Size(roi_sz_, roi_sz_), 1, gpu_mode);
}

bool RoiCornerPrior::predict(const cv::Mat& gray_u8,
                             const cv::Rect2f& box,
                             int cls_id,
                             std::array<cv::Point2d, 4>& out_corners) const {
    if (net_.empty() || out_names_.empty() || gray_u8.empty()) return false;

    const cv::Mat gray1 = ensure_gray_u8(gray_u8);

    const int kRoiSz = roi_sz_;
    constexpr double kPadScale = 1.48;
    const double bw = std::max(static_cast<double>(box.width), 4.0);
    const double bh = std::max(static_cast<double>(box.height), 4.0);
    const double cx = static_cast<double>(box.x) + 0.5 * static_cast<double>(box.width);
    const double cy = static_cast<double>(box.y) + 0.5 * static_cast<double>(box.height);
    const double S = std::max(kPadScale * std::max(bw, bh), 12.0);
    const double x0 = cx - 0.5 * S;
    const double y0 = cy - 0.5 * S;

    const float scale = static_cast<float>(kRoiSz / S);
    const cv::Matx23f M(scale, 0.0f, static_cast<float>(-x0 * kRoiSz / S),
                        0.0f, scale, static_cast<float>(-y0 * kRoiSz / S));
    cv::Mat patch_u8;
    const int interp = (S > static_cast<double>(kRoiSz)) ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::warpAffine(gray1, patch_u8, M, cv::Size(kRoiSz, kRoiSz), interp, cv::BORDER_REPLICATE);

    // Gentle 6% horizontal inset when sampling [p05, p95] contrast quantiles so slightly oversized
    // IFL-Net boxes grazing flanking bright LED lightbars do not inflate p95 and wash out digit contrast.
    const double inset_x = (box.width >= 14.0f) ? (0.06 * static_cast<double>(box.width)) : 0.0;
    const int ix0 = std::clamp(static_cast<int>(std::floor((box.x + inset_x - x0) * kRoiSz / S)), 0, kRoiSz - 2);
    const int iy0 = std::clamp(static_cast<int>(std::floor((box.y - y0) * kRoiSz / S)), 0, kRoiSz - 2);
    const int ix1 = std::clamp(static_cast<int>(std::ceil((box.x + box.width - inset_x - x0) * kRoiSz / S)), ix0 + 2, kRoiSz);
    const int iy1 = std::clamp(static_cast<int>(std::ceil((box.y + box.height - y0) * kRoiSz / S)), iy0 + 2, kRoiSz);

    std::vector<float> core_vals;
    core_vals.reserve(static_cast<size_t>((iy1 - iy0) * (ix1 - ix0)));
    for (int y = iy0; y < iy1; ++y) {
        const uchar* row = patch_u8.ptr<uchar>(y);
        for (int x = ix0; x < ix1; ++x) {
            core_vals.push_back(static_cast<float>(row[x]));
        }
    }
    float lo = 0.0f, hi = 255.0f;
    linear_quantile_range(core_vals, 0.05, 0.95, lo, hi);
    const float inv_span = 1.0f / std::max(hi - lo, 12.0f);

    const int dims[4] = {1, 1, kRoiSz, kRoiSz};
    cv::Mat blob(4, dims, CV_32F);
    float* dst = blob.ptr<float>();
    for (int y = 0; y < kRoiSz; ++y) {
        const uchar* row = patch_u8.ptr<uchar>(y);
        for (int x = 0; x < kRoiSz; ++x) {
            const float norm_v = (static_cast<float>(row[x]) - lo) * inv_span;
            dst[y * kRoiSz + x] = std::clamp(norm_v, 0.0f, 1.0f);
        }
    }

    cv::Mat out_raw;
    {
        std::lock_guard<std::mutex> lock(mu_);
        net_.setInput(blob);
        out_raw = net_.forward(out_names_[0]);
    }
    if (out_raw.empty() || out_raw.total() < 24) return false;
    cv::Mat out_f = out_raw.isContinuous() ? out_raw : out_raw.clone();
    if (out_f.depth() != CV_32F) out_f.convertTo(out_f, CV_32F);

    const int cid = std::clamp(cls_id, 0, 2);
    const float* coords = out_f.ptr<float>() + cid * 8;
    for (int k = 0; k < 4; ++k) {
        const double ux = static_cast<double>(coords[2 * k]);
        const double uy = static_cast<double>(coords[2 * k + 1]);
        if (!std::isfinite(ux) || !std::isfinite(uy)) return false;
        out_corners[k] = cv::Point2d(x0 + ux * S, y0 + uy * S);
    }
    return true;
}



}  // namespace tav_pose
