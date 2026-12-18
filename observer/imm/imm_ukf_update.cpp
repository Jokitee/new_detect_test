#include "imm_ukf_internal.hpp"

namespace sp_new {
using namespace imm_detail;

namespace {

ObjDecoupledImmUkf::Mat4 harden_plate_R(const ObjDecoupledImmUkf::Mat4& S2_pred_q,
                                        const ObjDecoupledImmUkf::Mat4& Rq_base,
                                        const ObjDecoupledImmUkf::Vec4& y2_q,
                                        int update_count) {
    using Mat4 = ObjDecoupledImmUkf::Mat4;
    Mat4 Rq = Rq_base;
    const Mat4 S2q_raw = 0.5 * (S2_pred_q + Rq + (S2_pred_q + Rq).transpose());

    // Guard against isolated mirror-yaw outliers while retaining valid 3D position bearing/range.
    if (update_count > 4) {
        const double s_yaw = std::max(S2q_raw(3, 3), 1e-12);
        const double nis_yaw = (y2_q[3] * y2_q[3]) / s_yaw;
        if (nis_yaw > 9.0) {
            const double r_factor = nis_yaw / 9.0;
            const double yaw_scale = std::min(r_factor * r_factor, 1e5);
            Rq(3, 3) = Rq_base(3, 3) + (yaw_scale - 1.0) * s_yaw;
        }
    }

    // S-scaled Huber inflation bounds Kalman step even when S_pred dominates R_base.
    const Mat4 S2q = 0.5 * (S2_pred_q + Rq + (S2_pred_q + Rq).transpose());
    const double d2_q = y2_q.dot(S2q.llt().solve(y2_q));
    if (d2_q > kChi2_4_99) {
        double ratio = d2_q / kChi2_4_99;
        if (update_count > 6 && d2_q > 60.0) {
            ratio *= (d2_q / 60.0);
        }
        ratio = std::min(ratio, 500.0);
        Rq += (ratio - 1.0) * S2q;
    }
    return Rq;
}

}  // namespace

void ObjDecoupledImmUkf::finalize_imm_and_update_common(
    int m_vis, double nis1, double nis2, double det1, double det2,
    double e_pos, double e_rot, double max_da, double& gamma_g_out) {

    const double nis_min = std::min(nis1, nis2);
    last_nis_ = mu_[0] * nis1 + mu_[1] * nis2;
    last_meas_dim_ = 4 * m_vis;
    const double chi2_95 = (m_vis == 1) ? kChi2_4_95 : kChi2_8_95;
    last_nis_failed_ = (nis_min > chi2_95);

    // Channel-decoupled EMA update for M2 Singer Q scaling
    const double tgt_pos = std::clamp(0.45 + (e_pos - 1.2) / 3.0, 0.45, 1.35);
    const double tgt_rot = std::clamp(0.35 + (e_rot - 1.0) / 2.2, 0.35, 1.35);
    const double ap = (tgt_pos > g_pos_) ? 0.70 : 0.18;
    const double ar = (tgt_rot > g_rot_) ? 0.70 : 0.18;
    g_pos_ = (1.0 - ap) * g_pos_ + ap * tgt_pos;
    g_rot_ = (1.0 - ar) * g_rot_ + ar * tgt_rot;

    // IMM mode likelihood
    const double m_z = static_cast<double>(4 * m_vis);
    const double logL1 = -0.5 * (m_z * std::log(kTwoPi) + std::log(std::max(det1, 1e-30)) + nis1);
    const double logL2 = -0.5 * (m_z * std::log(kTwoPi) + std::log(std::max(det2, 1e-30)) + nis2);
    const double m_max = std::max(logL1, logL2);
    const double L1 = std::exp(std::max(logL1 - m_max, -60.0));
    const double L2 = std::exp(std::max(logL2 - m_max, -60.0));
    Eigen::Vector2d num(L1 * c_bar_[0], L2 * c_bar_[1]);
    const double denom = std::max(num[0] + num[1], 1e-30);
    mu_[0] = std::clamp(num[0] / denom, 1e-4, 1.0 - 1e-4);
    mu_[1] = std::clamp(num[1] / denom, 1e-4, 1.0 - 1e-4);
    mu_ /= (mu_[0] + mu_[1]);

    // Soft geometry gain damping (56 deg limit)
    double gamma_g = 0.0;
    if (!cfg_.fixed_geometry) {
        const double r_var = std::min(P1_(8, 8), P2_(11, 11));
        const bool geom_identified = (r_var < 3.5e-4) && (update_count_ > 10);
        if (!jumped_) {
            gamma_g = 0.0;
        } else if (!geom_identified) {
            const bool steady_or_dual = (m_vis >= 2) || (mu_[0] > 0.50 && nis1 < chi2_95);
            gamma_g = (steady_or_dual && nis_min < chi2_95 && max_da < theta_alpha_rad_) ? 1.0 : 0.0;
        } else {
            if (nis1 < chi2_95 && max_da < theta_alpha_rad_) {
                const double ratio = mu_[0] / cfg_.theta_mu;
                gamma_g = std::clamp(ratio * ratio, 0.05, 1.0);
            } else {
                gamma_g = 0.0;
            }
        }
    }
    last_geom_gamma_ = gamma_g;
    last_geom_frozen_ = (gamma_g < 0.35);
    gamma_g_out = gamma_g;
}

void ObjDecoupledImmUkf::update_1plate(const ArmorObservation& obs, int aid) {
    if (aid != 0) jumped_ = true;
    update_count_++;

    const Mat4 R_base = compute_calibrated_R(obs.xyz, obs.yaw);
    const double c_yaw = std::atan2(obs.xyz.y(), obs.xyz.x());
    const double max_da = std::abs(wrap_rad(obs.yaw - c_yaw));

    Vec4 z_obs;
    z_obs << obs.ypd[0], obs.ypd[1], obs.ypd[2], obs.yaw;

    Vec4 zm1, zm2;
    Mat4 S1_pred, S2_pred;
    Eigen::Matrix<double, 11, 4> Pxz1;
    Eigen::Matrix<double, 14, 4> Pxz2;
    subspace_ukf_core<11, 4, 1>(x1_, P1_, kIdxA1, kIdxB1, {aid}, cfg_.armor_num, zm1, S1_pred, Pxz1);
    subspace_ukf_core<14, 7, 1>(x2_, P2_, kIdxA2, kIdxB2, {aid}, cfg_.armor_num, zm2, S2_pred, Pxz2);

    Vec4 y1 = z_obs - zm1;
    y1[0] = wrap_rad(y1[0]); y1[1] = wrap_rad(y1[1]); y1[3] = wrap_rad(y1[3]);
    Vec4 y2 = z_obs - zm2;
    y2[0] = wrap_rad(y2[0]); y2[1] = wrap_rad(y2[1]); y2[3] = wrap_rad(y2[3]);

    // Per-channel yaw protection + S-scaled Huber outlier variance inflation
    const Mat4 R_eff = harden_plate_R(S2_pred, R_base, y2, update_count_);
    Mat4 S2 = 0.5 * (S2_pred + R_eff + (S2_pred + R_eff).transpose());
    Mat4 S2_inv = S2.inverse();
    const double nis2 = y2.dot(S2_inv * y2);

    Mat4 S1 = 0.5 * (S1_pred + R_eff + (S1_pred + R_eff).transpose());
    Mat4 S1_inv = S1.inverse();
    const double nis1 = y1.dot(S1_inv * y1);

    // Exact Schur complement for e_pos and scalar division for e_rot
    const Eigen::Vector3d y_pos = y1.head<3>();
    const Eigen::Vector3d u = S1_inv.block<3, 1>(0, 3);
    const double v = std::max(S1_inv(3, 3), 1e-12);
    const double uy = u.dot(y_pos);
    const double nis_pos = y_pos.dot(S1_inv.block<3, 3>(0, 0) * y_pos) - (uy * uy) / v;
    const double yaw_nis = (y1[0] * y1[0]) / std::max(S1(0, 0), 1e-12);
    const double e_pos = std::max(nis_pos / 3.0, yaw_nis);
    const double e_rot = (y1[3] * y1[3]) / std::max(S1(3, 3), 1e-12);

    double gamma_g = 0.0;
    finalize_imm_and_update_common(
        1, nis1, nis2, S1.determinant(), S2.determinant(), e_pos, e_rot, max_da, gamma_g);

    Eigen::Matrix<double, 11, 4> K1 = Pxz1 * S1_inv;
    Eigen::Matrix<double, 14, 4> K2 = Pxz2 * S2_inv;
    K1.bottomRows<3>() *= gamma_g;
    K2.bottomRows<3>() *= gamma_g;

    x1_ += K1 * y1;
    x1_[6] = wrap_rad(x1_[6]);
    const Mat11 P1_upd = P1_ - K1 * Pxz1.transpose() - Pxz1 * K1.transpose() + K1 * S1 * K1.transpose();
    P1_ = 0.5 * (P1_upd + P1_upd.transpose());

    x2_ += K2 * y2;
    x2_[8] = wrap_rad(x2_[8]);
    const Mat14 P2_upd = P2_ - K2 * Pxz2.transpose() - Pxz2 * K2.transpose() + K2 * S2 * K2.transpose();
    P2_ = 0.5 * (P2_upd + P2_upd.transpose());

    clamp_geom(x1_[8], x1_[9]);
    clamp_geom(x2_[11], x2_[12]);
    fuse_mix();
}

void ObjDecoupledImmUkf::update_2plates(
    const ArmorObservation& obs0, const ArmorObservation& obs1, int aid0, int aid1) {
    jumped_ = true;
    update_count_++;

    const Mat4 R0 = compute_calibrated_R(obs0.xyz, obs0.yaw);
    const Mat4 R1 = compute_calibrated_R(obs1.xyz, obs1.yaw);
    const double da0 = std::abs(wrap_rad(obs0.yaw - std::atan2(obs0.xyz.y(), obs0.xyz.x())));
    const double da1 = std::abs(wrap_rad(obs1.yaw - std::atan2(obs1.xyz.y(), obs1.xyz.x())));
    const double max_da = std::max(da0, da1);

    Vec8 z_obs;
    z_obs << obs0.ypd[0], obs0.ypd[1], obs0.ypd[2], obs0.yaw,
             obs1.ypd[0], obs1.ypd[1], obs1.ypd[2], obs1.yaw;

    Vec8 zm1, zm2;
    Mat8 S1_pred, S2_pred;
    Eigen::Matrix<double, 11, 8> Pxz1;
    Eigen::Matrix<double, 14, 8> Pxz2;
    subspace_ukf_core<11, 4, 2>(x1_, P1_, kIdxA1, kIdxB1, {aid0, aid1}, cfg_.armor_num, zm1, S1_pred, Pxz1);
    subspace_ukf_core<14, 7, 2>(x2_, P2_, kIdxA2, kIdxB2, {aid0, aid1}, cfg_.armor_num, zm2, S2_pred, Pxz2);

    Vec8 y1 = z_obs - zm1;
    Vec8 y2 = z_obs - zm2;
    for (int c : {0, 1, 3, 4, 5, 7}) {
        y1[c] = wrap_rad(y1[c]);
        y2[c] = wrap_rad(y2[c]);
    }

    Mat8 R_stack = Mat8::Zero();
    for (int q = 0; q < 2; ++q) {
        const int c0 = 4 * q;
        const Mat4& Rq = (q == 0) ? R0 : R1;
        R_stack.block<4, 4>(c0, c0) = harden_plate_R(
            S2_pred.block<4, 4>(c0, c0), Rq, y2.segment<4>(c0), update_count_);
    }

    Mat8 S1 = 0.5 * (S1_pred + R_stack + (S1_pred + R_stack).transpose());
    Mat8 S2 = 0.5 * (S2_pred + R_stack + (S2_pred + R_stack).transpose());
    const Mat8 S1_inv = S1.inverse();
    const Mat8 S2_inv = S2.inverse();
    const double nis1 = y1.dot(S1_inv * y1);
    const double nis2 = y2.dot(S2_inv * y2);

    // 6D positional energy + closed-form 2x2 rotational energy
    constexpr std::array<int, 6> kPos6 = {0, 1, 2, 4, 5, 6};
    Eigen::Matrix<double, 6, 1> yp6;
    Eigen::Matrix<double, 6, 6> S1p6;
    for (int i = 0; i < 6; ++i) {
        yp6[i] = y1[kPos6[i]];
        for (int j = 0; j < 6; ++j) {
            S1p6(i, j) = S1(kPos6[i], kPos6[j]);
        }
    }
    S1p6 = (0.5 * (S1p6 + S1p6.transpose())).eval();
    const double nis_pos = yp6.dot(S1p6.llt().solve(yp6));
    const double yaw_nis = std::max(
        (y1[0] * y1[0]) / std::max(S1(0, 0), 1e-12),
        (y1[4] * y1[4]) / std::max(S1(4, 4), 1e-12));
    const double e_pos = std::max(nis_pos / 6.0, yaw_nis);

    const double ar = S1(3, 3), br = S1(3, 7), dr = S1(7, 7);
    const double det_r = std::max(ar * dr - br * br, 1e-15);
    const double r0 = y1[3], r1 = y1[7];
    const double e_rot = 0.5 * (dr * r0 * r0 - 2.0 * br * r0 * r1 + ar * r1 * r1) / det_r;

    double gamma_g = 0.0;
    finalize_imm_and_update_common(
        2, nis1, nis2, S1.determinant(), S2.determinant(), e_pos, e_rot, max_da, gamma_g);

    Eigen::Matrix<double, 11, 8> K1 = Pxz1 * S1_inv;
    Eigen::Matrix<double, 14, 8> K2 = Pxz2 * S2_inv;
    K1.bottomRows<3>() *= gamma_g;
    K2.bottomRows<3>() *= gamma_g;

    x1_ += K1 * y1;
    x1_[6] = wrap_rad(x1_[6]);
    const Mat11 P1_upd = P1_ - K1 * Pxz1.transpose() - Pxz1 * K1.transpose() + K1 * S1 * K1.transpose();
    P1_ = 0.5 * (P1_upd + P1_upd.transpose());

    x2_ += K2 * y2;
    x2_[8] = wrap_rad(x2_[8]);
    const Mat14 P2_upd = P2_ - K2 * Pxz2.transpose() - Pxz2 * K2.transpose() + K2 * S2 * K2.transpose();
    P2_ = 0.5 * (P2_upd + P2_upd.transpose());

    clamp_geom(x1_[8], x1_[9]);
    clamp_geom(x2_[11], x2_[12]);
    fuse_mix();
}

void ObjDecoupledImmUkf::update_batch(const std::vector<ArmorObservation>& obs_list) {
    if (!initialized_ || obs_list.empty()) return;
    if (obs_list.size() == 1) {
        const int aid = match_single_armor(obs_list[0]);
        update_1plate(obs_list[0], aid);
        return;
    }
    const auto aids = match_two_armors(obs_list[0], obs_list[1]);
    update_2plates(obs_list[0], obs_list[1], aids[0], aids[1]);
}

ImmUkfEstimate ObjDecoupledImmUkf::step(double dt, const std::vector<ArmorObservation>& obs_list) {
    if (!initialized_) {
        if (!obs_list.empty()) {
            init_from_obs(obs_list[0]);
            if (obs_list.size() >= 2) {
                std::vector<ArmorObservation> rest(obs_list.begin() + 1, obs_list.end());
                update_batch(rest);
            }
        }
        return estimate();
    }
    predict(dt);
    update_batch(obs_list);
    return estimate();
}

PredictedState ObjDecoupledImmUkf::predict_future(double dt_lead) const {
    PredictedState ps;
    if (!initialized_) return ps;

    Eigen::Matrix3d Fs_xy, Q_dummy, Fs_th;
    singer_block(dt_lead, alpha_xy_, cfg_.sigma_a_xy, Fs_xy, Q_dummy);
    singer_block(dt_lead, alpha_theta_, cfg_.sigma_alpha, Fs_th, Q_dummy);

    const double px1 = x1_[0] + x1_[1] * dt_lead;
    const double py1 = x1_[2] + x1_[3] * dt_lead;
    const double pz1 = x1_[4] + x1_[5] * dt_lead;
    const double th1 = wrap_rad(x1_[6] + x1_[7] * dt_lead);
    const double om1 = x1_[7];

    const double px2 = Fs_xy.row(0).dot(x2_.segment<3>(0));
    const double py2 = Fs_xy.row(0).dot(x2_.segment<3>(3));
    const double pz2 = x2_[6] + x2_[7] * dt_lead;
    const double th2 = wrap_rad(Fs_th.row(0).dot(x2_.segment<3>(8)));
    const double om2 = Fs_th.row(1).dot(x2_.segment<3>(8));

    ps.xc = mu_[0] * px1 + mu_[1] * px2;
    ps.yc = mu_[0] * py1 + mu_[1] * py2;
    ps.zc = mu_[0] * pz1 + mu_[1] * pz2;
    ps.theta = circular_mean_2(th1, th2, mu_[0], mu_[1]);
    ps.omega = mu_[0] * om1 + mu_[1] * om2;
    ps.r = x_mix_[11];
    ps.l = x_mix_[12];
    ps.h = x_mix_[13];
    return ps;
}

void ObjDecoupledImmUkf::predict_future_inplace(double dt_lead) {
    if (!initialized_ || dt_lead <= 0.0) return;

    Eigen::Matrix3d Fs_xy, Q_dummy, Fs_th;
    singer_block(dt_lead, alpha_xy_, cfg_.sigma_a_xy, Fs_xy, Q_dummy);
    singer_block(dt_lead, alpha_theta_, cfg_.sigma_alpha, Fs_th, Q_dummy);

    // Advance M1 (CV) and M2 (Singer) purely open-loop without mixing
    x1_[0] += x1_[1] * dt_lead;
    x1_[2] += x1_[3] * dt_lead;
    x1_[4] += x1_[5] * dt_lead;
    x1_[6] = wrap_rad(x1_[6] + x1_[7] * dt_lead);

    x2_.segment<3>(0) = (Fs_xy * x2_.segment<3>(0)).eval();
    x2_.segment<3>(3) = (Fs_xy * x2_.segment<3>(3)).eval();
    x2_[6] += x2_[7] * dt_lead;
    x2_.segment<3>(8) = (Fs_th * x2_.segment<3>(8)).eval();
    x2_[8] = wrap_rad(x2_[8]);

    fuse_mix();
}

ImmUkfEstimate ObjDecoupledImmUkf::estimate() const {
    ImmUkfEstimate e;
    e.xc = x_mix_[0]; e.vx = x_mix_[1]; e.ax = x_mix_[2];
    e.yc = x_mix_[3]; e.vy = x_mix_[4]; e.ay = x_mix_[5];
    e.zc = x_mix_[6]; e.vz = x_mix_[7];
    e.theta = x_mix_[8]; e.omega = x_mix_[9]; e.alpha_w = x_mix_[10];
    e.r = x_mix_[11]; e.l = x_mix_[12]; e.h = x_mix_[13];
    e.mu_maneuver = mu_[1];
    e.nis = last_nis_;
    e.geom_gamma = last_geom_gamma_;
    e.g_pos = g_pos_;
    e.g_rot = g_rot_;
    e.jumped = jumped_;
    e.geom_frozen = last_geom_frozen_;
    e.update_count = update_count_;
    return e;
}

ObjDecoupledImmUkf::Vec11 ObjDecoupledImmUkf::state_11d() const {
    return estimate().to_11d();
}

bool ObjDecoupledImmUkf::diverged() const {
    if (!initialized_) return false;
    const double r = x_mix_[11];
    const double r2 = x_mix_[11] + x_mix_[12];
    const bool finite = x_mix_.allFinite();
    return !(finite && r > 0.05 && r < 0.5 && r2 > 0.05 && r2 < 0.5);
}

}  // namespace sp_new
