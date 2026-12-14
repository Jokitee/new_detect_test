#include "rm_ros/pose_node.hpp"
#include "tools/sched.hpp"
#include "tools/log.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <future>

namespace fs = std::filesystem;

namespace rm::ros {

PoseNode::PoseNode(tools::cfg::RuntimeConfig cfg) : cfg_(std::move(cfg)) {}

bool PoseNode::init() {
    ready_ = false;
    cached_priors_.clear();

    const std::string tpl_path = tools::cfg::Loader::resolve_project_path(cfg_.templates_path);
    if (!fs::exists(tpl_path)) {
        RM_ERR_DETAIL("PoseNode", "3D character template CSV file not found", tpl_path);
        return false;
    }

    try {
        templates_ = tav_pose::load_templates_csv(tpl_path);
        if (templates_.empty()) {
            RM_ERR_DETAIL("PoseNode", "Loaded template CSV contains zero templates", tpl_path);
            return false;
        }
    } catch (const std::exception& e) {
        RM_ERR_DETAIL("PoseNode", "Failed to parse 3D template CSV", e.what());
        return false;
    }

    if (cfg_.enable_corner_prior != 0) {
        const std::string corner_path =
            tools::cfg::Loader::resolve_project_path(cfg_.corner_model_path);
        if (!fs::exists(corner_path)) {
            RM_WARN_DETAIL("PoseNode", "Corner prior ONNX missing; fallback to cold-start M1",
                              corner_path);
        } else {
            try {
                const tav_pose::GpuMode gpu_mode =
                    tools::sched::Manager::resolve_gpu_mode(cfg_.scheduler);
                corner_prior_ = std::make_unique<tav_pose::RoiCornerPrior>(corner_path, gpu_mode);
            } catch (const std::exception& e) {
                RM_WARN_DETAIL("PoseNode", "Failed to load RoiCornerPrior; fallback to cold-start M1",
                                  e.what());
                corner_prior_.reset();
            }
        }
    }

    ready_ = true;
    return true;
}

void PoseNode::shutdown() {
    corner_prior_.reset();
    templates_.clear();
    cached_priors_.clear();
    ready_ = false;
}

std::vector<std::string> PoseNode::template_class_names() const {
    std::vector<std::string> names;
    names.reserve(templates_.size());
    for (const auto& t : templates_) {
        names.push_back(t.name);
    }
    return names;
}

std::string PoseNode::corner_backend_summary() const {
    return corner_prior_ ? corner_prior_->backend_status().summary : "disabled";
}

bool PoseNode::passes_gate(const tav_pose::PoseResult& pose) const noexcept {
    if (!pose.valid) return false;
    if (cfg_.enable_m1_gate == 0) return true;
    if (pose.edge_frac < cfg_.m1_min_edge_frac) return false;
    if (pose.edge_med_px > cfg_.m1_max_edge_med_px) return false;
    if (cfg_.m1_min_phot_contrast > 0.0 && pose.phot_contrast < cfg_.m1_min_phot_contrast) {
        return false;
    }
    return true;
}

bool PoseNode::lookup_cached_prior(int cls_id,
                                   const cv::Rect2f& box,
                                   tav_pose::PosePrior& out) const {
    if (cfg_.enable_m1_prior == 0) return false;
    const cv::Point2f c(box.x + 0.5f * box.width, box.y + 0.5f * box.height);
    const double max_dist = std::max(45.0, 1.35 * std::hypot(box.width, box.height));
    double best_d = max_dist;
    const CachedPrior* best = nullptr;

    for (const auto& cp : cached_priors_) {
        if (cp.cls_id != cls_id || cp.age_frames > 2) continue;
        const double d = std::hypot(cp.center.x - c.x, cp.center.y - c.y);
        if (d < best_d) {
            best_d = d;
            best = &cp;
        }
    }
    if (!best) return false;
    out.rvec = best->rvec;
    out.tvec = best->tvec;
    out.rot_pen_per_deg = cfg_.m1_prior_rot_penalty;
    out.trans_pen_per_mm = cfg_.m1_prior_trans_penalty;
    out.valid = true;
    return true;
}

PoseArrayMsg PoseNode::process(const ImageFrameMsg& frame, const DetectionArrayMsg& dets) {
    PoseArrayMsg out;
    out.seq = frame.seq;
    out.stamp = frame.stamp;

    if (!ready_) {
        RM_WARN_THROTTLED("PoseNode", "Pose solve skipped because node is not initialized", 3000);
        return out;
    }

 // 老化短时缓存先验
    for (auto& cp : cached_priors_) {
        ++cp.age_frames;
    }
    cached_priors_.erase(
        std::remove_if(cached_priors_.begin(), cached_priors_.end(),
                       [](const CachedPrior& c) { return c.age_frames > 2; }),
        cached_priors_.end());

    const cv::Mat& bgr = frame.undistorted_bgr.empty() ? frame.bgr : frame.undistorted_bgr;
    if (bgr.empty() || dets.detections.empty()) {
        return out;
    }

    const auto t0 = std::chrono::steady_clock::now();
    cv::Mat gray;
    if (bgr.channels() == 3) {
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = bgr;
    }

 // 按置信度排序并应用单帧目标上限
    std::vector<tav_pose::Detection> work = dets.detections;
    std::sort(work.begin(), work.end(), [](const auto& a, const auto& b) {
        return a.conf > b.conf;
    });
    if (cfg_.max_targets_per_frame > 0 &&
        static_cast<int>(work.size()) > cfg_.max_targets_per_frame) {
        work.resize(static_cast<size_t>(cfg_.max_targets_per_frame));
    }

    auto solve_one = [&](const tav_pose::Detection& d) -> PoseItemMsg {
        PoseItemMsg item;
        item.det = d;
        if (d.cls_id < 0 || d.cls_id >= static_cast<int>(templates_.size())) {
            RM_WARN_THROTTLED_DETAIL("PoseNode", "Detection class ID out of template range",
                                        2000, "cls_id=" + std::to_string(d.cls_id));
            return item;
        }
        const tav_pose::CharTemplate& tpl = templates_[static_cast<size_t>(d.cls_id)];
        tav_pose::PosePrior prior;
        const bool has_prior = lookup_cached_prior(d.cls_id, d.box, prior);
        item.used_prior = has_prior;

        if (corner_prior_) {
            item.pose = tav_pose::SparseEdgePoseSolver::solve_cold_start_hybrid(
                gray, d.box, tpl, frame.active_K, corner_prior_.get(), 14,
                cfg_.enable_fast_1d_edge != 0, has_prior ? &prior : nullptr);
        } else {
            item.pose = tav_pose::SparseEdgePoseSolver::solve_cold_start(
                gray, d.box, tpl, frame.active_K, 14, has_prior ? &prior : nullptr);
        }
        item.passed_gate = passes_gate(item.pose);
        return item;
    };

    const bool use_parallel =
        (cfg_.scheduler.enable_thread_opt != 0) &&
        (cfg_.scheduler.enable_cpu_core_limit == 0 || cfg_.scheduler.max_cpu_cores > 1) &&
        (work.size() > 1);

    out.items.reserve(work.size());
    if (use_parallel) {
        std::vector<std::future<PoseItemMsg>> futs;
        futs.reserve(work.size());
        for (const auto& d : work) {
            futs.push_back(std::async(std::launch::async, solve_one, d));
        }
        for (auto& f : futs) {
            out.items.push_back(f.get());
        }
    } else {
        for (const auto& d : work) {
            out.items.push_back(solve_one(d));
        }
    }

    for (const auto& item : out.items) {
        if (item.used_prior) ++out.prior_used_count;
        if (item.passed_gate) {
            ++out.accepted_count;
            CachedPrior cp;
            cp.cls_id = item.det.cls_id;
            cp.center = cv::Point2f(item.det.box.x + 0.5f * item.det.box.width,
                                    item.det.box.y + 0.5f * item.det.box.height);
            cp.rvec = item.pose.rvec;
            cp.tvec = item.pose.tvec;
            cp.age_frames = 0;
            cached_priors_.push_back(cp);
        } else {
            ++out.rejected_count;
        }
    }

    out.solve_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace rm {
namespace ros

