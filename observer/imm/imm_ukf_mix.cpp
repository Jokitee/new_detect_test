#include "imm_ukf_internal.hpp"

namespace sp_new {
using namespace imm_detail;

ObjDecoupledImmUkf::ObjDecoupledImmUkf(const ImmUkfConfig& cfg) {
    configure(cfg);
}

void ObjDecoupledImmUkf::configure(const ImmUkfConfig& cfg) {
    cfg_ = cfg;
    alpha_xy_ = 1.0 / std::max(cfg_.tau_xy, 1e-4);
    alpha_theta_ = 1.0 / std::max(cfg_.tau_theta, 1e-4);
    theta_alpha_rad_ = cfg_.theta_alpha_deg * kPi / 180.0;
    reset();
}

void ObjDecoupledImmUkf::reset() {
    initialized_ = false;
    jumped_ = false;
    last_geom_frozen_ = false;
    last_nis_failed_ = false;
    update_count_ = 0;
    last_meas_dim_ = 4;
    x1_.setZero();
    P1_.setIdentity();
    x2_.setZero();
    P2_.setIdentity();
    x_mix_.setZero();
    mu_ << 0.75, 0.25;
    c_bar_ << 0.75, 0.25;
    g_pos_ = 0.55;
    g_rot_ = 0.55;
    last_nis_ = 0.0;
    last_geom_gamma_ = 1.0;
}

void ObjDecoupledImmUkf::init_from_obs(const ArmorObservation& obs) {
    const double r0 = cfg_.r_init;
    const double cx = obs.xyz.x() + r0 * std::cos(obs.yaw);
    const double cy = obs.xyz.y() + r0 * std::sin(obs.yaw);
    const double cz = obs.xyz.z();
    const double th = wrap_rad(obs.yaw);

    const double p_r = cfg_.fixed_geometry ? 1e-6 : 0.01;
    const double p_l = cfg_.fixed_geometry ? 1e-8 : 0.01;
    const double p_h = cfg_.fixed_geometry ? 1e-8 : 0.005;

    x1_ << cx, 0.0, cy, 0.0, cz, 0.0, th, 0.0, r0, 0.0, 0.0;
    P1_.setZero();
    P1_.diagonal() << 0.25, 64.0, 0.25, 64.0, 0.25, 64.0, 0.4, 100.0, p_r, p_l, p_h;

    const double sa2 = cfg_.sigma_a_xy * cfg_.sigma_a_xy;
    const double sal2 = cfg_.sigma_alpha * cfg_.sigma_alpha;
    x2_ << cx, 0.0, 0.0, cy, 0.0, 0.0, cz, 0.0, th, 0.0, 0.0, r0, 0.0, 0.0;
    P2_.setZero();
    P2_.diagonal() << 0.25, 64.0, sa2, 0.25, 64.0, sa2, 0.25, 64.0, 0.4, 100.0, sal2, p_r, p_l, p_h;

    mu_ << 0.75, 0.25;
    c_bar_ = mu_;
    x_mix_ = x2_;
    g_pos_ = 0.55;
    g_rot_ = 0.55;
    initialized_ = true;
    jumped_ = false;
    last_geom_frozen_ = false;
    last_nis_failed_ = false;
    last_nis_ = 0.0;
    update_count_ = 1;
}

void ObjDecoupledImmUkf::build_FQ1(double dt, Mat11& F, Mat11& Q) const {
    Eigen::Matrix2d F_cv, Q1, Qz, Q2;
    cv_block(dt, cfg_.nu1_steady, F_cv, Q1);
    cv_block(dt, cfg_.nu_z, F_cv, Qz);
    cv_block(dt, cfg_.nu2_steady, F_cv, Q2);
    F.setIdentity();
    Q.setZero();
    F.block<2, 2>(0, 0) = F_cv; Q.block<2, 2>(0, 0) = Q1;
    F.block<2, 2>(2, 2) = F_cv; Q.block<2, 2>(2, 2) = Q1;
    F.block<2, 2>(4, 4) = F_cv; Q.block<2, 2>(4, 4) = Qz;
    F.block<2, 2>(6, 6) = F_cv; Q.block<2, 2>(6, 6) = Q2;
}

void ObjDecoupledImmUkf::build_FQ2(double dt, Mat14& F, Mat14& Q) const {
    const double sa_eff = cfg_.sigma_a_xy * std::sqrt(g_pos_);
    const double sal_eff = cfg_.sigma_alpha * std::sqrt(g_rot_);
    Eigen::Matrix3d Fs_xy, Qs_xy, Fs_th, Qs_th;
    Eigen::Matrix2d F_z, Q_z;
    singer_block(dt, alpha_xy_, sa_eff, Fs_xy, Qs_xy);
    cv_block(dt, cfg_.nu_z, F_z, Q_z);
    singer_block(dt, alpha_theta_, sal_eff, Fs_th, Qs_th);

    F.setIdentity();
    Q.setZero();
    F.block<3, 3>(0, 0) = Fs_xy; Q.block<3, 3>(0, 0) = Qs_xy;
    F.block<3, 3>(3, 3) = Fs_xy; Q.block<3, 3>(3, 3) = Qs_xy;
    F.block<2, 2>(6, 6) = F_z;   Q.block<2, 2>(6, 6) = Q_z;
    F.block<3, 3>(8, 8) = Fs_th; Q.block<3, 3>(8, 8) = Qs_th;
}

void ObjDecoupledImmUkf::fuse_mix() {
    Vec14 x1_14 = Vec14::Zero();
    for (int i = 0; i < 11; ++i) {
        x1_14[kIdx11In14[i]] = x1_[i];
    }
    x_mix_ = mu_[0] * x1_14 + mu_[1] * x2_;
    x_mix_[8] = circular_mean_2(x1_14[8], x2_[8], mu_[0], mu_[1]);
}

void ObjDecoupledImmUkf::clamp_geom(double& r, double& l) const {
    if (cfg_.fixed_geometry) {
        r = cfg_.r_init;
        l = 0.0;
        return;
    }
    r = std::clamp(r, cfg_.r_min, cfg_.r_max);
    const double r2 = std::clamp(r + l, cfg_.r_min, cfg_.r_max);
    l = r2 - r;
}

void ObjDecoupledImmUkf::predict(double dt) {
    if (!initialized_ || dt <= 0.0) return;

    const double p11 = std::exp(-dt / cfg_.tau_stay_1);
    const double p22 = std::exp(-dt / cfg_.tau_stay_2);
    Eigen::Matrix2d Pi;
    Pi << p11, 1.0 - p11,
          1.0 - p22, p22;

    c_bar_ = (Pi.transpose() * mu_).cwiseMax(1e-12);
    Eigen::Matrix2d mu_cond;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            mu_cond(i, j) = Pi(i, j) * mu_[i] / c_bar_[j];
        }
    }

    // Object-decoupled mixing: share fused rigid geometry without (dg)(dg)^T mode-spread inflation
    const Eigen::Vector3d g_shared = mu_[0] * x1_.segment<3>(8) + mu_[1] * x2_.segment<3>(11);
    Vec11 x1_sync = x1_;
    x1_sync.segment<3>(8) = g_shared;
    Vec14 x2_sync = x2_;
    x2_sync.segment<3>(11) = g_shared;

    Vec11 x2_to_1;
    Mat11 P2_to_1;
    for (int i = 0; i < 11; ++i) {
        x2_to_1[i] = x2_sync[kIdx11In14[i]];
        for (int j = 0; j < 11; ++j) {
            P2_to_1(i, j) = P2_(kIdx11In14[i], kIdx11In14[j]);
        }
    }

    Vec14 x1_to_2 = Vec14::Zero();
    Mat14 P1_to_2 = Mat14::Zero();
    for (int i = 0; i < 11; ++i) {
        x1_to_2[kIdx11In14[i]] = x1_sync[i];
        for (int j = 0; j < 11; ++j) {
            P1_to_2(kIdx11In14[i], kIdx11In14[j]) = P1_(i, j);
        }
    }
    P1_to_2(2, 2)  += g_pos_ * cfg_.sigma_a_xy * cfg_.sigma_a_xy;
    P1_to_2(5, 5)  += g_pos_ * cfg_.sigma_a_xy * cfg_.sigma_a_xy;
    P1_to_2(10, 10) += g_rot_ * cfg_.sigma_alpha * cfg_.sigma_alpha;

    // Mix for M1 (11D)
    const double w10 = mu_cond(0, 0), w11 = mu_cond(1, 0);
    Vec11 x01 = w10 * x1_sync + w11 * x2_to_1;
    x01[6] = circular_mean_2(x1_sync[6], x2_to_1[6], w10, w11);
    Vec11 d11 = x1_sync - x01; d11[6] = wrap_rad(d11[6]); d11.segment<3>(8).setZero();
    Vec11 d21 = x2_to_1 - x01; d21[6] = wrap_rad(d21[6]); d21.segment<3>(8).setZero();
    Mat11 P01 = w10 * (P1_ + d11 * d11.transpose()) + w11 * (P2_to_1 + d21 * d21.transpose());
    P01 = (0.5 * (P01 + P01.transpose())).eval();

    // Mix for M2 (14D)
    const double w20 = mu_cond(0, 1), w21 = mu_cond(1, 1);
    Vec14 x02 = w20 * x1_to_2 + w21 * x2_sync;
    x02[8] = circular_mean_2(x1_to_2[8], x2_sync[8], w20, w21);
    Vec14 d12 = x1_to_2 - x02; d12[8] = wrap_rad(d12[8]); d12.segment<3>(11).setZero();
    Vec14 d22 = x2_sync - x02; d22[8] = wrap_rad(d22[8]); d22.segment<3>(11).setZero();
    Mat14 P02 = w20 * (P1_to_2 + d12 * d12.transpose()) + w21 * (P2_ + d22 * d22.transpose());
    P02 = (0.5 * (P02 + P02.transpose())).eval();

    Mat11 F1, Q1;
    build_FQ1(dt, F1, Q1);
    x1_ = F1 * x01;
    x1_[6] = wrap_rad(x1_[6]);
    const Mat11 P1_raw = F1 * P01 * F1.transpose() + Q1;
    P1_ = 0.5 * (P1_raw + P1_raw.transpose());

    Mat14 F2, Q2;
    build_FQ2(dt, F2, Q2);
    x2_ = F2 * x02;
    x2_[8] = wrap_rad(x2_[8]);
    const Mat14 P2_raw = F2 * P02 * F2.transpose() + Q2;
    P2_ = 0.5 * (P2_raw + P2_raw.transpose());

    fuse_mix();
}

Eigen::Vector3d ObjDecoupledImmUkf::h_armor_xyz(const Vec14& x, int armor_id) const {
    const double ang = wrap_rad(x[8] + armor_id * (kTwoPi / static_cast<double>(cfg_.armor_num)));
    const bool use_lh = (cfg_.armor_num == 4) && (armor_id == 1 || armor_id == 3);
    const double ri = use_lh ? (x[11] + x[12]) : x[11];
    const double zi = use_lh ? (x[6] + x[13]) : x[6];
    return {x[0] - ri * std::cos(ang), x[3] - ri * std::sin(ang), zi};
}

std::vector<Eigen::Vector4d> ObjDecoupledImmUkf::armor_xyza_list() const {
    std::vector<Eigen::Vector4d> out;
    out.reserve(cfg_.armor_num);
    const double step_ang = kTwoPi / static_cast<double>(cfg_.armor_num);
    for (int i = 0; i < cfg_.armor_num; ++i) {
        const double ang = wrap_rad(x_mix_[8] + i * step_ang);
        const Eigen::Vector3d p = h_armor_xyz(x_mix_, i);
        out.emplace_back(p.x(), p.y(), p.z(), ang);
    }
    return out;
}

namespace {

struct ArmorCand {
    double dist;
    int id;
    Eigen::Vector4d xyza;
};

std::vector<ArmorCand> sorted_top_armors(const std::vector<Eigen::Vector4d>& list) {
    std::vector<ArmorCand> cands;
    cands.reserve(list.size());
    for (int i = 0; i < static_cast<int>(list.size()); ++i) {
        cands.push_back({list[i].head<3>().norm(), i, list[i]});
    }
    std::sort(cands.begin(), cands.end(), [](const ArmorCand& a, const ArmorCand& b) {
        return a.dist < b.dist;
    });
    if (cands.size() > 3) cands.resize(3);
    return cands;
}

double armor_match_cost(const ArmorObservation& obs, const Eigen::Vector4d& xyza) {
    const Eigen::Vector3d ypd_p = ObjDecoupledImmUkf::xyz2ypd(xyza.head<3>());
    const double d_eff = std::max(0.5 * (obs.ypd[2] + ypd_p[2]), 0.4);
    const double e_bear = std::abs(ObjDecoupledImmUkf::wrap_rad(obs.ypd[0] - ypd_p[0]));
    const double e_pit  = std::abs(ObjDecoupledImmUkf::wrap_rad(obs.ypd[1] - ypd_p[1]));
    const double e_lat  = d_eff * std::hypot(e_bear, e_pit);
    const double e_rad  = std::abs(obs.ypd[2] - ypd_p[2]);
    const double e_yaw  = std::abs(ObjDecoupledImmUkf::wrap_rad(obs.yaw - xyza[3]));
    // Saturate yaw discrepancy so a mirror flip cannot override a 0.31 m spatial mismatch.
    return (e_lat / 0.08) + (e_rad / 0.35) + std::min(e_yaw, 0.90) / 0.35;
}

}  // namespace

int ObjDecoupledImmUkf::match_single_armor(const ArmorObservation& obs) const {
    const auto cands = sorted_top_armors(armor_xyza_list());
    int best_id = cands[0].id;
    double min_err = std::numeric_limits<double>::max();
    for (const auto& c : cands) {
        const double err = armor_match_cost(obs, c.xyza);
        if (err < min_err) {
            min_err = err;
            best_id = c.id;
        }
    }
    return best_id;
}

std::array<int, 2> ObjDecoupledImmUkf::match_two_armors(
    const ArmorObservation& obs0, const ArmorObservation& obs1) const {
    const auto cands = sorted_top_armors(armor_xyza_list());
    const int n_top = static_cast<int>(cands.size());
    std::array<int, 2> best_pair = {cands[0].id, cands[std::min(1, n_top - 1)].id};
    double best_cost = std::numeric_limits<double>::max();
    for (int a = 0; a < n_top; ++a) {
        const double e0 = armor_match_cost(obs0, cands[a].xyza);
        for (int b = 0; b < n_top; ++b) {
            if (cands[b].id == cands[a].id) continue;
            const double e1 = armor_match_cost(obs1, cands[b].xyza);
            if (e0 + e1 < best_cost) {
                best_cost = e0 + e1;
                best_pair = {cands[a].id, cands[b].id};
            }
        }
    }
    return best_pair;
}



}  // namespace sp_new
