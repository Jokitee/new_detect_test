#include "observer/pure_m1_bridge.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

namespace sp_new {

namespace {
Eigen::Matrix3d make_R_armor_to_m1() {
    Eigen::Matrix3d R;
    R << 0.0, -1.0,  0.0,
         0.0,  0.0, -1.0,
         1.0,  0.0,  0.0;
    return R;
}


bool has_distortion(const tav_pose::CameraIntrinsics& K) {
    return (K.k1 != 0.0 || K.k2 != 0.0 || K.p1 != 0.0 || K.p2 != 0.0 || K.k3 != 0.0);
}

std::vector<cv::Point2f> make_fallback_box_corners(const cv::Rect2f& b, int cols, int rows) {
    const float x0 = std::clamp(b.x, 0.0f, static_cast<float>(cols - 1));
    const float y0 = std::clamp(b.y, 0.0f, static_cast<float>(rows - 1));
    const float x1 = std::clamp(b.x + b.width, x0 + 1.0f, static_cast<float>(cols));
    const float y1 = std::clamp(b.y + b.height, y0 + 1.0f, static_cast<float>(rows));
    return {cv::Point2f(x0, y0), cv::Point2f(x1, y0), cv::Point2f(x1, y1), cv::Point2f(x0, y1)};
}


}  // namespace

std::list<SolvedArmor> PureM1ArmorDetector::detect(const cv::Mat& raw_bgr,
                                                   const tav_pose::CameraIntrinsics* active_K,
                                                   BridgeDetectionStats* stats_out) {
    const std::vector<ExternalPosePrior> ext_priors = std::move(external_priors_);
    external_priors_.clear();

    std::list<SolvedArmor> out;
    if (raw_bgr.empty()) return out;

    K_last_ = active_K ? *active_K : K_base_;

    cv::Mat bgr;
    if (use_undistort_ && has_distortion(K_last_) && K_last_.fx > 1.0 && K_last_.fy > 1.0) {
        ensure_undistort_maps(raw_bgr.size(), K_last_);
        cv::remap(raw_bgr, bgr, map1_, map2_, cv::INTER_LINEAR);
    } else {
        bgr = raw_bgr;
    }
    last_undistorted_bgr_ = bgr;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<tav_pose::Detection> dets;
    cv::Mat gray;
    bool has_gray = false;
    auto ensure_gray = [&]() {
        if (!has_gray) {
            if (bgr.channels() >= 3) {
                cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
            } else {
                gray = bgr;
            }
            has_gray = true;
        }
    };
    bool used_tracker = false;

    if (use_tracking_ && has_prev_track_ && frames_since_redetect_ < redetect_every_ &&
        prev_cls_id_ >= 0 && prev_cls_id_ < static_cast<int>(templates_.size())) {
        ensure_gray();
        const auto m1_trk = tav_pose::SparseEdgePoseSolver::solve_tracking(
            gray, prev_rvec_, prev_tvec_, templates_[prev_cls_id_], K_last_, 16);
        if (m1_trk.valid && m1_trk.edge_frac >= 0.45 && m1_trk.edge_med_px <= 1.8) {
            used_tracker = true;
            frames_since_redetect_++;
            prev_rvec_ = m1_trk.rvec;
            prev_tvec_ = m1_trk.tvec;

            const auto pts = tav_pose::SparseEdgePoseSolver::project_points(
                templates_[prev_cls_id_], m1_trk.rvec, m1_trk.tvec, K_last_);
            float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
            for (const auto& p : pts) {
                x0 = std::min(x0, static_cast<float>(p.x));
                y0 = std::min(y0, static_cast<float>(p.y));
                x1 = std::max(x1, static_cast<float>(p.x));
                y1 = std::max(y1, static_cast<float>(p.y));
            }
            const cv::Rect2f trk_box(x0, y0, std::max(4.0f, x1 - x0), std::max(4.0f, y1 - y0));

            cv::Mat rmat_m1_cv;
            cv::Rodrigues(m1_trk.rvec, rmat_m1_cv);
            Eigen::Matrix3d R_m1_to_cam;
            cv::cv2eigen(rmat_m1_cv, R_m1_to_cam);
            const Eigen::Matrix3d R_armor2cam = R_m1_to_cam * make_R_armor_to_m1();
            const Eigen::Vector3d xyz_cam_m(
                m1_trk.tvec[0] * 1e-3, m1_trk.tvec[1] * 1e-3, m1_trk.tvec[2] * 1e-3);

            auto_aim::ArmorName aname;
            auto_aim::ArmorType atype;
            auto_aim::ArmorPriority aprio;
            map_class_to_armor(prev_cls_id_, templates_[prev_cls_id_].name, one_as_big_, aname, atype, aprio);
            auto pts4 = project_armor_corners(xyz_cam_m, R_armor2cam, K_last_, atype);
            if (pts4.size() != 4) pts4 = make_fallback_box_corners(trk_box, bgr.cols, bgr.rows);

            cv::Rect ibox(static_cast<int>(std::round(trk_box.x)),
                          static_cast<int>(std::round(trk_box.y)),
                          static_cast<int>(std::round(trk_box.width)),
                          static_cast<int>(std::round(trk_box.height)));
            auto_aim::Armor armor(0, 0.99f, ibox, pts4);
            armor.color = infer_lightbar_color(bgr, trk_box);
            armor.name = aname;
            armor.type = atype;
            armor.priority = aprio;
            armor.duplicated = false;
            armor.center_norm = cv::Point2f(armor.center.x / bgr.cols, armor.center.y / bgr.rows);

            if (stats_out) {
                stats_out->raw_yolo_count = 1;
                stats_out->m1_accepted_count = 1;
                stats_out->m1_rejected_count = 0;
                stats_out->m1_prior_used_count = 1;
                stats_out->det_ms = 0.0;
                stats_out->m1_ms = m1_trk.solve_ms;
            }
            out.push_back(SolvedArmor{armor, m1_trk, xyz_cam_m, R_armor2cam, true});
            return out;
        }
        has_prev_track_ = false;
    }

    if (!used_tracker) {
        dets = detector_->detect(bgr);
        frames_since_redetect_ = 0;
    }
    const auto t_det = std::chrono::steady_clock::now();
    if (!dets.empty()) {
        ensure_gray();
    }

    std::vector<tav_pose::PosePrior> matched_priors(dets.size());
    int prior_used_count = 0;
    if (m1_prior_enable_) {
        for (size_t i = 0; i < dets.size(); ++i) {
            const auto& d = dets[i];
            const float bcx = d.box.x + 0.5f * d.box.width;
            const float bcy = d.box.y + 0.5f * d.box.height;
            const float bscale = std::max(d.box.width, d.box.height);

            auto_aim::ArmorName aname;
            auto_aim::ArmorType atype;
            auto_aim::ArmorPriority aprio;
            map_class_to_armor(d.cls_id, d.cls_name, one_as_big_, aname, atype, aprio);

            // Tier A: IMU-compensated observer-predicted camera pose prior (highest priority)
            double best_dist = 0.85 * std::max(static_cast<double>(bscale), 16.0) + 24.0;
            int best_ext = -1;
            for (size_t j = 0; j < ext_priors.size(); ++j) {
                const auto& ep = ext_priors[j];
                if (!ep.pose_prior.valid || ep.armor_name != aname) continue;
                const double dist = std::hypot(
                    static_cast<double>(ep.projected_center.x - bcx),
                    static_cast<double>(ep.projected_center.y - bcy));
                if (dist < best_dist) {
                    best_dist = dist;
                    best_ext = static_cast<int>(j);
                }
            }
            if (best_ext >= 0) {
                matched_priors[i] = ext_priors[best_ext].pose_prior;
                matched_priors[i].rot_pen_per_deg = m1_prior_rot_penalty_;
                matched_priors[i].trans_pen_per_mm = m1_prior_trans_penalty_;
                matched_priors[i].valid = true;
                prior_used_count++;
                continue;
            }

            // Tier B: Short-horizon previous-frame camera pose cache (handles detecting / multi-target)
            double best_cache_dist = 0.75 * std::max(static_cast<double>(bscale), 16.0) + 20.0;
            int best_cache = -1;
            for (size_t j = 0; j < cached_priors_.size(); ++j) {
                const auto& cp = cached_priors_[j];
                if (cp.cls_id != d.cls_id || cp.age > 2) continue;
                const float s_hi = std::max(bscale, cp.box_scale);
                const float s_lo = std::max(std::min(bscale, cp.box_scale), 4.0f);
                if (s_hi / s_lo > 1.6f) continue;
                const double dist = std::hypot(
                    static_cast<double>(cp.center.x - bcx),
                    static_cast<double>(cp.center.y - bcy));
                if (dist < best_cache_dist) {
                    best_cache_dist = dist;
                    best_cache = static_cast<int>(j);
                }
            }
            if (best_cache >= 0) {
                matched_priors[i].rvec = cached_priors_[best_cache].rvec;
                matched_priors[i].tvec = cached_priors_[best_cache].tvec;
                matched_priors[i].rot_pen_per_deg = m1_prior_rot_penalty_;
                matched_priors[i].trans_pen_per_mm = m1_prior_trans_penalty_;
                matched_priors[i].valid = true;
                prior_used_count++;
            }
        }
    }

    std::vector<tav_pose::PoseResult> poses(dets.size());
    const auto t_m1_0 = std::chrono::steady_clock::now();
    if (dets.size() == 1) {
        const auto& d = dets[0];
        if (d.cls_id >= 0 && d.cls_id < static_cast<int>(templates_.size())) {
            const tav_pose::PosePrior* p_ptr = matched_priors[0].valid ? &matched_priors[0] : nullptr;
            poses[0] = tav_pose::SparseEdgePoseSolver::solve_cold_start_hybrid(
                gray, d.box, templates_[d.cls_id], K_last_, corner_prior_.get(), 14, fast_1d_, p_ptr);
        }
    } else if (dets.size() > 1) {
        cv::parallel_for_(cv::Range(0, static_cast<int>(dets.size())), [&](const cv::Range& range) {
            for (int i = range.start; i < range.end; ++i) {
                const auto& d = dets[i];
                if (d.cls_id >= 0 && d.cls_id < static_cast<int>(templates_.size())) {
                    const tav_pose::PosePrior* p_ptr = matched_priors[i].valid ? &matched_priors[i] : nullptr;
                    poses[i] = tav_pose::SparseEdgePoseSolver::solve_cold_start_hybrid(
                        gray, d.box, templates_[d.cls_id], K_last_, corner_prior_.get(), 14, fast_1d_, p_ptr);
                }
            }
        });
    }
    const auto t_m1_1 = std::chrono::steady_clock::now();

    const Eigen::Matrix3d R_armor_to_m1 = make_R_armor_to_m1();
    const Eigen::Matrix3d R_cam2world = R_gimbal2world_ * R_camera2gimbal_;
    auto pitch_roll_err_deg = [&](const cv::Vec3d& rv, double exp_pitch_deg) -> double {
        cv::Mat rm_cv;
        cv::Rodrigues(rv, rm_cv);
        Eigen::Matrix3d R_m1_to_cam;
        cv::cv2eigen(rm_cv, R_m1_to_cam);
        const Eigen::Matrix3d R_a2w = R_cam2world * (R_m1_to_cam * R_armor_to_m1);
        constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;
        const double pit = std::atan2(-R_a2w(2, 0), std::hypot(R_a2w(2, 1), R_a2w(2, 2))) * kRad2Deg;
        const double rol = std::atan2(R_a2w(2, 1), R_a2w(2, 2)) * kRad2Deg;
        return std::abs(pit - exp_pitch_deg) + 0.35 * std::abs(rol);
    };

    int accepted = 0;
    int rejected = 0;
    std::vector<CachedPosePrior> next_cache;
    next_cache.reserve(dets.size() + cached_priors_.size());

    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& det = dets[i];
        auto& m1 = poses[i];

        auto_aim::ArmorName aname;
        auto_aim::ArmorType atype;
        auto_aim::ArmorPriority aprio;
        map_class_to_armor(det.cls_id, det.cls_name, one_as_big_, aname, atype, aprio);

        // Disambiguate planar IPPE mirror flips using physical armor pitch (+15 deg ground, -15 deg outpost)
        if (m1.valid && m1.has_alt && has_cam2world_extrinsic_) {
            const bool alt_fit_ok =
                (m1.alt_edge_frac >= std::max(0.45, m1.edge_frac - 0.15)) &&
                (m1.alt_edge_med_px <= std::max(1.8, m1.edge_med_px + 0.55)) &&
                (m1.alt_phot_contrast >= 0.60 * std::max(m1.phot_contrast, 1.0));
            if (alt_fit_ok) {
                const double exp_pit = (aname == auto_aim::ArmorName::outpost) ? -15.0 : 15.0;
                const double err0 = pitch_roll_err_deg(m1.rvec, exp_pit);
                const double err1 = pitch_roll_err_deg(m1.alt_rvec, exp_pit);
                if (err1 + 6.0 < err0) {
                    std::swap(m1.rvec, m1.alt_rvec);
                    std::swap(m1.tvec, m1.alt_tvec);
                    std::swap(m1.edge_med_px, m1.alt_edge_med_px);
                    std::swap(m1.edge_frac, m1.alt_edge_frac);
                    std::swap(m1.phot_contrast, m1.alt_phot_contrast);
                    m1.euler_yxz_deg = tav_pose::SparseEdgePoseSolver::rvec_to_euler_yxz_deg(m1.rvec);
                    m1.mirror_gap = -m1.mirror_gap;
                }
            }
        }

        const bool gate_pass = m1.valid &&
                               (!m1_gate_enable_ ||
                                (m1.edge_frac >= m1_min_edge_frac_ &&
                                 m1.edge_med_px <= m1_max_edge_med_px_ &&
                                 m1.phot_contrast >= m1_min_phot_contrast_));
        if (!gate_pass) {
            rejected++;
            continue;
        }
        accepted++;

        next_cache.push_back(CachedPosePrior{
            det.cls_id,
            cv::Point2f(det.box.x + 0.5f * det.box.width, det.box.y + 0.5f * det.box.height),
            std::max(det.box.width, det.box.height),
            m1.rvec,
            m1.tvec,
            0});

        cv::Mat rmat_m1_cv;
        cv::Rodrigues(m1.rvec, rmat_m1_cv);
        Eigen::Matrix3d R_m1_to_cam;
        cv::cv2eigen(rmat_m1_cv, R_m1_to_cam);
        const Eigen::Matrix3d R_armor2cam = R_m1_to_cam * R_armor_to_m1;
        const Eigen::Vector3d xyz_cam_m(
            m1.tvec[0] * 1e-3, m1.tvec[1] * 1e-3, m1.tvec[2] * 1e-3);

        auto pts4 = project_armor_corners(xyz_cam_m, R_armor2cam, K_last_, atype);
        if (pts4.size() != 4) pts4 = make_fallback_box_corners(det.box, bgr.cols, bgr.rows);

        cv::Rect ibox(static_cast<int>(std::round(det.box.x)),
                      static_cast<int>(std::round(det.box.y)),
                      static_cast<int>(std::round(det.box.width)),
                      static_cast<int>(std::round(det.box.height)));
        auto_aim::Armor armor(0, det.conf, ibox, pts4);
        armor.color = infer_lightbar_color(bgr, det.box);
        armor.name = aname;
        armor.type = atype;
        armor.priority = aprio;
        armor.duplicated = false;
        armor.center_norm = cv::Point2f(armor.center.x / bgr.cols, armor.center.y / bgr.rows);

        out.push_back(SolvedArmor{armor, m1, xyz_cam_m, R_armor2cam, true});
    }

    // Retain non-overlapping short-horizon cached priors for up to 2 missed frames
    for (auto cp : cached_priors_) {
        cp.age += 1;
        if (cp.age > 2) continue;
        bool replaced = false;
        for (const auto& nc : next_cache) {
            if (nc.cls_id == cp.cls_id &&
                std::hypot(nc.center.x - cp.center.x, nc.center.y - cp.center.y) <
                    0.5f * std::max(nc.box_scale, 16.0f) + 12.0f) {
                replaced = true;
                break;
            }
        }
        if (!replaced && next_cache.size() < 8) {
            next_cache.push_back(cp);
        }
    }
    cached_priors_.swap(next_cache);

    if (use_tracking_ && dets.size() == 1 && out.size() == 1) {
        has_prev_track_ = true;
        prev_cls_id_ = dets[0].cls_id;
        prev_rvec_ = poses[0].rvec;
        prev_tvec_ = poses[0].tvec;
    } else {
        has_prev_track_ = false;
    }

    if (stats_out) {
        stats_out->raw_yolo_count = static_cast<int>(dets.size());
        stats_out->m1_accepted_count = accepted;
        stats_out->m1_rejected_count = rejected;
        stats_out->m1_prior_used_count = prior_used_count;
        stats_out->det_ms = std::chrono::duration<double, std::milli>(t_det - t0).count();
        stats_out->m1_ms = std::chrono::duration<double, std::milli>(t_m1_1 - t_m1_0).count();
    }
    return out;
}

}  // namespace sp_new

