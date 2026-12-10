#include "sp_new/imm_ukf_observer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sp_new {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kSubScale7 = 2.6457513110645907;  // sqrt(7.0) for alpha_u=1, kappa_u=0
constexpr double kSubWm0 = 0.0;
constexpr double kSubWc0 = 2.0;                    // 0 + (1 - 1^2 + 2)
constexpr double kSubWi = 1.0 / 14.0;              // 0.5 / 7.0
constexpr double kChi2_4_99 = 13.277;
constexpr double kChi2_4_95 = 9.488;
constexpr double kChi2_8_95 = 15.507;

using Mat7 = ObjDecoupledImmUkf::Mat7;
using Vec7 = ObjDecoupledImmUkf::Vec7;

double circular_mean_2(double a0, double a1, double w0, double w1) {
    return std::atan2(w0 * std::sin(a0) + w1 * std::sin(a1),
                      w0 * std::cos(a0) + w1 * std::cos(a1));
}

/// Factorize 7x7 SPD matrix with jitter + eigendecomposition fallback; returns LLT + lower factor L.
Eigen::LLT<Mat7> safe_llt_7(const Mat7& A, Mat7& L_out) {
    const Mat7 S = 0.5 * (A + A.transpose());
    double jitter = 0.0;
    for (int i = 0; i < 7; ++i) {
        Eigen::LLT<Mat7> llt(S + jitter * Mat7::Identity());
        if (llt.info() == Eigen::Success) {
            L_out = llt.matrixL();
            return llt;
        }
        jitter = (jitter == 0.0) ? 1e-10 : jitter * 10.0;
    }
    Eigen::SelfAdjointEigenSolver<Mat7> es(S);
    Vec7 vals = es.eigenvalues().cwiseMax(1e-9);
    const Mat7 S_psd = es.eigenvectors() * vals.asDiagonal() * es.eigenvectors().transpose()
                     + 1e-10 * Mat7::Identity();
    Eigen::LLT<Mat7> llt(S_psd);
    L_out = llt.matrixL();
    return llt;
}

/// Core 7D Subspace UKF measurement transform for M = 1 (4D) or M = 2 (8D) stacked armor observations.
template <int N, int NB, int M>
void subspace_ukf_core(
    const Eigen::Matrix<double, N, 1>& x_prior,
    const Eigen::Matrix<double, N, N>& P_prior,
    const std::array<int, 7>& idx_a,
    const std::array<int, NB>& idx_b,
    const std::array<int, M>& aids,
    int armor_num,
    Eigen::Matrix<double, 4 * M, 1>& z_mean,
    Eigen::Matrix<double, 4 * M, 4 * M>& S_pred,
    Eigen::Matrix<double, N, 4 * M>& P_xz) {

    constexpr int kDimZ = 4 * M;
    Vec7 xa;
    Mat7 Paa;
    Eigen::Matrix<double, NB, 7> Pba;
    for (int i = 0; i < 7; ++i) {
        xa[i] = x_prior[idx_a[i]];
        for (int j = 0; j < 7; ++j) {
            Paa(i, j) = P_prior(idx_a[i], idx_a[j]);
        }
        for (int r = 0; r < NB; ++r) {
            Pba(r, i) = P_prior(idx_b[r], idx_a[i]);
        }
    }
    Paa = (0.5 * (Paa + Paa.transpose())).eval();

    Mat7 L_a;
    Eigen::LLT<Mat7> llt_a = safe_llt_7(Paa, L_a);

    // 15 Sigma points in 7D subspace [xc, yc, zc, theta, r, l, h]
    Eigen::Matrix<double, 15, 7> Xa;
    Xa.row(0) = xa.transpose();
    for (int r = 0; r < 7; ++r) {
        const Vec7 delta = kSubScale7 * L_a.col(r);
        Xa.row(1 + r) = (xa + delta).transpose();
        Xa.row(8 + r) = (xa - delta).transpose();
        Xa(1 + r, 3) = ObjDecoupledImmUkf::wrap_rad(Xa(1 + r, 3));
        Xa(8 + r, 3) = ObjDecoupledImmUkf::wrap_rad(Xa(8 + r, 3));
    }

    Eigen::Matrix<double, 15, kDimZ> Z;
    const double step_ang = kTwoPi / static_cast<double>(armor_num);

    for (int q = 0; q < M; ++q) {
        const int aid = aids[q];
        const int c0 = 4 * q;
        const bool use_lh = (armor_num == 4) && (aid == 1 || aid == 3);

        double s_yaw = 0.0, c_yaw = 0.0;
        double s_pit = 0.0, c_pit = 0.0;
        double d_sum = 0.0;
        double s_ang = 0.0, c_ang = 0.0;

        for (int s = 0; s < 15; ++s) {
            const double ang = ObjDecoupledImmUkf::wrap_rad(Xa(s, 3) + aid * step_ang);
            const double ri = use_lh ? (Xa(s, 4) + Xa(s, 5)) : Xa(s, 4);
            const double zi = use_lh ? (Xa(s, 2) + Xa(s, 6)) : Xa(s, 2);
            const double px = Xa(s, 0) - ri * std::cos(ang);
            const double py = Xa(s, 1) - ri * std::sin(ang);
            const double pz = zi;
            const double rho = std::max(std::hypot(px, py), 1e-9);
            const double dist = std::sqrt(px * px + py * py + pz * pz);
            const double yaw_b = std::atan2(py, px);
            const double pit_b = std::atan2(pz, rho);

            Z(s, c0 + 0) = yaw_b;
            Z(s, c0 + 1) = pit_b;
            Z(s, c0 + 2) = dist;
            Z(s, c0 + 3) = ang;

            const double wm = (s == 0) ? kSubWm0 : kSubWi;
            if (wm != 0.0) {
                s_yaw += wm * std::sin(yaw_b);
                c_yaw += wm * std::cos(yaw_b);
                s_pit += wm * std::sin(pit_b);
                c_pit += wm * std::cos(pit_b);
                d_sum += wm * dist;
                s_ang += wm * std::sin(ang);
                c_ang += wm * std::cos(ang);
            }
        }
        z_mean[c0 + 0] = std::atan2(s_yaw, c_yaw);
        z_mean[c0 + 1] = std::atan2(s_pit, c_pit);
        z_mean[c0 + 2] = d_sum;
        z_mean[c0 + 3] = std::atan2(s_ang, c_ang);
    }

    S_pred.setZero();
    Eigen::Matrix<double, 7, kDimZ> Paz = Eigen::Matrix<double, 7, kDimZ>::Zero();

    for (int s = 0; s < 15; ++s) {
        const double wc = (s == 0) ? kSubWc0 : kSubWi;
        Eigen::Matrix<double, kDimZ, 1> dz = Z.row(s).transpose() - z_mean;
        for (int q = 0; q < M; ++q) {
            const int c0 = 4 * q;
            dz[c0 + 0] = ObjDecoupledImmUkf::wrap_rad(dz[c0 + 0]);
            dz[c0 + 1] = ObjDecoupledImmUkf::wrap_rad(dz[c0 + 1]);
            dz[c0 + 3] = ObjDecoupledImmUkf::wrap_rad(dz[c0 + 3]);
        }
        Vec7 dxa = Xa.row(s).transpose() - xa;
        dxa[3] = ObjDecoupledImmUkf::wrap_rad(dxa[3]);

        S_pred.noalias() += wc * (dz * dz.transpose());
        Paz.noalias() += wc * (dxa * dz.transpose());
    }
    S_pred = (0.5 * (S_pred + S_pred.transpose())).eval();

    // Exact conditional cross-covariance reusing already-computed 7x7 LLT factor!
    const Eigen::Matrix<double, 7, kDimZ> invPaa_Paz = llt_a.solve(Paz);
    const Eigen::Matrix<double, NB, kDimZ> Pbz = Pba * invPaa_Paz;

    P_xz.setZero();
    for (int i = 0; i < 7; ++i) {
        P_xz.row(idx_a[i]) = Paz.row(i);
    }
    for (int r = 0; r < NB; ++r) {
        P_xz.row(idx_b[r]) = Pbz.row(r);
    }
}

}  // namespace

double ObjDecoupledImmUkf::wrap_rad(double angle) {
    double r = std::fmod(angle + kPi, kTwoPi);
    if (r < 0.0) r += kTwoPi;
    return r - kPi;
}

Eigen::Vector3d ObjDecoupledImmUkf::xyz2ypd(const Eigen::Vector3d& xyz) {
    const double rho = std::hypot(xyz.x(), xyz.y());
    const double d = xyz.norm();
    return {std::atan2(xyz.y(), xyz.x()), std::atan2(xyz.z(), std::max(rho, 1e-9)), d};
}

ObjDecoupledImmUkf::Mat4 ObjDecoupledImmUkf::compute_calibrated_R(
    const Eigen::Vector3d& xyz_obs, double yaw_obs) {
    const double center_yaw = std::atan2(xyz_obs.y(), xyz_obs.x());
    const double da = wrap_rad(yaw_obs - center_yaw);
    const double s_da = std::abs(std::sin(da));
    const double d = xyz_obs.norm();
    const double sig_b = 0.004;
    const double sig_d = 0.04 + 0.10 * s_da + 0.005 * d * d;
    const double sig_a = 0.05 + 0.04 * (d / 5.0) + 0.05 * s_da * s_da;
    Mat4 R = Mat4::Zero();
    R(0, 0) = sig_b * sig_b;
    R(1, 1) = sig_b * sig_b;
    R(2, 2) = sig_d * sig_d;
    R(3, 3) = sig_a * sig_a;
    return R;
}

void ObjDecoupledImmUkf::cv_block(double dt, double nu, Eigen::Matrix2d& F, Eigen::Matrix2d& Q) {
    F << 1.0, dt,
         0.0, 1.0;
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt2 * dt2;
    Q << 0.25 * dt4, 0.5 * dt3,
         0.5 * dt3,  dt2;
    Q *= nu;
}

void ObjDecoupledImmUkf::singer_block(
    double dt, double alpha, double sigma_a, Eigen::Matrix3d& F, Eigen::Matrix3d& Q) {
    if (alpha <= 1e-6 || dt <= 0.0) {
        F << 1.0, dt,  0.5 * dt * dt,
             0.0, 1.0, dt,
             0.0, 0.0, 1.0;
        Q.setZero();
        return;
    }

    const double beta = alpha * dt;
    const double sa2 = sigma_a * sigma_a;
    double f13, f23, f33;
    double q11, q12, q13, q22, q23, q33;

    if (beta < 0.05) {
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;
        const double dt5 = dt4 * dt;
        const double b2 = beta * beta;
        const double b3 = b2 * beta;
        f13 = dt2 * (0.5 - beta / 6.0 + b2 / 24.0 - b3 / 120.0);
        f23 = dt * (1.0 - 0.5 * beta + b2 / 6.0 - b3 / 24.0);
        f33 = std::exp(-beta);
        q11 = sa2 * alpha * dt5 * (0.1 - beta / 18.0 + 5.0 * b2 / 252.0);
        q12 = sa2 * alpha * dt4 * (0.25 - beta / 6.0 + 5.0 * b2 / 72.0);
        q13 = sa2 * alpha * dt3 * (1.0 / 3.0 - beta / 3.0 + 11.0 * b2 / 60.0);
        q22 = sa2 * alpha * dt3 * (2.0 / 3.0 - 0.5 * beta + 7.0 * b2 / 30.0);
        q23 = sa2 * alpha * dt2 * (1.0 - beta + 7.0 * b2 / 12.0);
        q33 = sa2 * 2.0 * beta * (1.0 - beta + 2.0 * b2 / 3.0);
    } else {
        const double eb = std::exp(-beta);
        const double e2b = eb * eb;
        const double a2 = alpha * alpha;
        const double a3 = a2 * alpha;
        const double a4 = a3 * alpha;
        const double b2 = beta * beta;
        const double b3 = b2 * beta;
        f13 = (eb + beta - 1.0) / a2;
        f23 = (1.0 - eb) / alpha;
        f33 = eb;
        q11 = (sa2 / a4) * (1.0 - e2b + 2.0 * beta - 2.0 * b2 + (2.0 / 3.0) * b3 - 4.0 * beta * eb);
        q12 = (sa2 / a3) * (1.0 - 2.0 * beta + b2 - 2.0 * (1.0 - beta) * eb + e2b);
        q13 = (sa2 / a2) * (1.0 - 2.0 * beta * eb - e2b);
        q22 = (sa2 / a2) * (2.0 * beta - 3.0 + 4.0 * eb - e2b);
        q23 = (sa2 / alpha) * ((1.0 - eb) * (1.0 - eb));
        q33 = sa2 * (1.0 - e2b);
    }

    F << 1.0, dt,  f13,
         0.0, 1.0, f23,
         0.0, 0.0, f33;
    Q << q11, q12, q13,
         q12, q22, q23,
         q13, q23, q33;
    Q = (0.5 * (Q + Q.transpose())).eval();
}

void ObjDecoupledImmUkf::subspace_ukf_4d(
    const Vec14& x_prior, const Mat14& P_prior,
    int armor_id, int armor_num,
    Vec4& z_mean, Mat4& S_pred, Eigen::Matrix<double, 14, 4>& P_xz) {
    subspace_ukf_core<14, 7, 1>(
        x_prior, P_prior, kIdxA2, kIdxB2, std::array<int, 1>{armor_id},
        armor_num, z_mean, S_pred, P_xz);
}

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

int ObjDecoupledImmUkf::match_single_armor(const ArmorObservation& obs) const {
    struct Cand { double dist; int id; Eigen::Vector4d xyza; };
    const auto list = armor_xyza_list();
    std::vector<Cand> cands;
    cands.reserve(list.size());
    for (int i = 0; i < static_cast<int>(list.size()); ++i) {
        cands.push_back({list[i].head<3>().norm(), i, list[i]});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.dist < b.dist;
    });

    const int n_top = std::min(3, static_cast<int>(cands.size()));
    int best_id = cands[0].id;
    double min_err = std::numeric_limits<double>::max();
    for (int k = 0; k < n_top; ++k) {
        const Eigen::Vector3d ypd_p = xyz2ypd(cands[k].xyza.head<3>());
        const double err = std::abs(wrap_rad(obs.yaw - cands[k].xyza[3]))
                         + std::abs(wrap_rad(obs.ypd[0] - ypd_p[0]));
        if (err < min_err) {
            min_err = err;
            best_id = cands[k].id;
        }
    }
    return best_id;
}

std::array<int, 2> ObjDecoupledImmUkf::match_two_armors(
    const ArmorObservation& obs0, const ArmorObservation& obs1) const {
    struct Cand { double dist; int id; Eigen::Vector4d xyza; };
    const auto list = armor_xyza_list();
    std::vector<Cand> cands;
    cands.reserve(list.size());
    for (int i = 0; i < static_cast<int>(list.size()); ++i) {
        cands.push_back({list[i].head<3>().norm(), i, list[i]});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.dist < b.dist;
    });

    const int n_top = std::min(3, static_cast<int>(cands.size()));
    std::array<int, 2> best_pair = {cands[0].id, cands[std::min(1, n_top - 1)].id};
    double best_cost = std::numeric_limits<double>::max();
    for (int a = 0; a < n_top; ++a) {
        const Eigen::Vector3d p0 = xyz2ypd(cands[a].xyza.head<3>());
        const double e0 = std::abs(wrap_rad(obs0.yaw - cands[a].xyza[3]))
                        + std::abs(wrap_rad(obs0.ypd[0] - p0[0]));
        for (int b = 0; b < n_top; ++b) {
            if (cands[b].id == cands[a].id) continue;
            const Eigen::Vector3d p1 = xyz2ypd(cands[b].xyza.head<3>());
            const double e1 = std::abs(wrap_rad(obs1.yaw - cands[b].xyza[3]))
                            + std::abs(wrap_rad(obs1.ypd[0] - p1[0]));
            if (e0 + e1 < best_cost) {
                best_cost = e0 + e1;
                best_pair = {cands[a].id, cands[b].id};
            }
        }
    }
    return best_pair;
}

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

    // Fast-path Huber outlier variance inflation reusing S2_inv
    Mat4 R_eff = R_base;
    Mat4 S2 = 0.5 * (S2_pred + R_eff + (S2_pred + R_eff).transpose());
    Mat4 S2_inv = S2.inverse();
    double nis2 = y2.dot(S2_inv * y2);
    if (nis2 > kChi2_4_99) {
        R_eff = R_base * std::min(nis2 / kChi2_4_99, 100.0);
        S2 = 0.5 * (S2_pred + R_eff + (S2_pred + R_eff).transpose());
        S2_inv = S2.inverse();
        nis2 = y2.dot(S2_inv * y2);
    }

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
    R_stack.block<4, 4>(0, 0) = R0;
    R_stack.block<4, 4>(4, 4) = R1;

    // Per-plate Huber check using M2 4x4 blocks
    for (int q = 0; q < 2; ++q) {
        const int c0 = 4 * q;
        const Mat4 Rq = (q == 0) ? R0 : R1;
        const Mat4 S2q = 0.5 * (S2_pred.block<4, 4>(c0, c0) + Rq
                              + (S2_pred.block<4, 4>(c0, c0) + Rq).transpose());
        const Vec4 yq = y2.segment<4>(c0);
        const double d2_q = yq.dot(S2q.llt().solve(yq));
        if (d2_q > kChi2_4_99) {
            R_stack.block<4, 4>(c0, c0) = Rq * std::min(d2_q / kChi2_4_99, 100.0);
        }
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
