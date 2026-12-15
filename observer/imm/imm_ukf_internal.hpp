#pragma once

#include "observer/imm_ukf_observer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace sp_new {
namespace imm_detail {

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

inline double circular_mean_2(double a0, double a1, double w0, double w1) {
    return std::atan2(w0 * std::sin(a0) + w1 * std::sin(a1),
                      w0 * std::cos(a0) + w1 * std::cos(a1));
}

/// Factorize 7x7 SPD matrix with jitter + eigendecomposition fallback; returns LLT + lower factor L.
inline Eigen::LLT<Mat7> safe_llt_7(const Mat7& A, Mat7& L_out) {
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



}  // namespace imm_detail
}  // namespace sp_new
