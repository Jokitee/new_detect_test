#include <Eigen/Dense>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "observer/imm_ukf_observer.hpp"

using sp_new::ArmorObservation;
using sp_new::ImmUkfConfig;
using sp_new::ObjDecoupledImmUkf;

namespace {

constexpr double kPi = 3.14159265358979323846;

bool verify_singer_discretization() {
    const double alpha = 1.0 / 0.30;
    const double sigma_a = 4.2;
    for (double dt : {1.0 / 60.0, 0.005, 0.25}) {
        Eigen::Matrix3d F_ex, Q_ex;
        ObjDecoupledImmUkf::singer_block(dt, alpha, sigma_a, F_ex, Q_ex);
        const int n_q = 400;
        const double ds = dt / n_q;
        Eigen::Matrix3d Q_num = Eigen::Matrix3d::Zero();
        const Eigen::Vector3d e3(0.0, 0.0, 1.0);
        for (int i = 0; i < n_q; ++i) {
            const double s = (i + 0.5) * ds;
            Eigen::Matrix3d Fs, Qd;
            ObjDecoupledImmUkf::singer_block(s, alpha, sigma_a, Fs, Qd);
            const Eigen::Vector3d b = Fs * e3;
            Q_num += (b * b.transpose()) * (2.0 * alpha * sigma_a * sigma_a * ds);
        }
        const double rel_err = (Q_ex - Q_num).cwiseAbs().maxCoeff()
                             / std::max(Q_num.cwiseAbs().maxCoeff(), 1e-12);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Q_ex);
        const double eig_min = es.eigenvalues().minCoeff();
        if (rel_err >= 1e-4 || eig_min < -1e-15) {
            std::printf("[FAIL] Singer Q mismatch dt=%.4f rel_err=%.3e eig_min=%.3e\n", dt, rel_err, eig_min);
            return false;
        }
    }
    std::printf("[PASS] Singer closed-form F(dt) & Q(dt) verified vs numerical quadrature + PSD.\n");
    return true;
}

Eigen::Vector3d gt_armor_xyz(const Eigen::Vector3d& p, double th, double r, double l, double h, int id) {
    const double ang = ObjDecoupledImmUkf::wrap_rad(th + id * 0.5 * kPi);
    const bool use_lh = (id == 1 || id == 3);
    const double ri = use_lh ? (r + l) : r;
    const double zi = use_lh ? (p.z() + h) : p.z();
    return {p.x() - ri * std::cos(ang), p.y() - ri * std::sin(ang), zi};
}

}  // namespace

int main() {
    if (!verify_singer_discretization()) return 1;

    // Generate 6.0s 60Hz step_maneuver synthetic sequence & benchmark C++ Eigen latency
    constexpr double dt = 1.0 / 60.0;
    constexpr int n_steps = 360;
    constexpr double r_gt = 0.22, l_gt = 0.04, h_gt = 0.02;

    std::mt19937_64 rng(1000);
    std::normal_distribution<double> N01(0.0, 1.0);

    Eigen::Vector3d p(4.2, -0.4, 0.10);
    Eigen::Vector3d v(0.0, 0.0, 0.0);
    double theta = 0.1;

    std::vector<std::vector<ArmorObservation>> frames(n_steps);
    std::vector<Eigen::Vector3d> gt_centers(n_steps);
    std::vector<double> gt_omegas(n_steps);

    for (int k = 0; k < n_steps; ++k) {
        if (k > 0) {
            constexpr int sub = 10;
            const double hs = dt / sub;
            for (int s = 0; s < sub; ++s) {
                const double ts = (k - 1) * dt + (s + 0.5) * hs;
                Eigen::Vector3d a(0.0, 0.0, 0.0);
                if (ts >= 1.0 && ts < 1.55) a = {0.0, 5.2, 0.0};
                else if (ts >= 2.1 && ts < 2.65) a = {0.0, -5.8, 0.0};
                else if (ts >= 3.3 && ts < 3.9) a = {-4.5, -3.5, 0.0};
                else if (ts >= 4.4 && ts < 4.95) a = {4.5, 3.8, 0.0};
                p += v * hs + 0.5 * a * hs * hs;
                v += a * hs;
                theta = ObjDecoupledImmUkf::wrap_rad(theta + 3.5 * hs);
            }
        }
        gt_centers[k] = p;
        gt_omegas[k] = 3.5;

        struct Vis { double abs_da; Eigen::Vector3d xyz; double yaw; };
        std::vector<Vis> vis;
        for (int i = 0; i < 4; ++i) {
            const Eigen::Vector3d axyz = gt_armor_xyz(p, theta, r_gt, l_gt, h_gt, i);
            const double ayaw = ObjDecoupledImmUkf::wrap_rad(theta + i * 0.5 * kPi);
            const double da = ObjDecoupledImmUkf::wrap_rad(ayaw - std::atan2(axyz.y(), axyz.x()));
            if (std::abs(da) <= 62.0 * kPi / 180.0) {
                vis.push_back({std::abs(da), axyz, ayaw});
            }
        }
        std::sort(vis.begin(), vis.end(), [](const Vis& a, const Vis& b) { return a.abs_da < b.abs_da; });
        const int take = (vis.size() >= 2 && vis[1].abs_da <= 54.0 * kPi / 180.0) ? 2 : (vis.empty() ? 0 : 1);
        for (int q = 0; q < take; ++q) {
            const Eigen::Vector3d ypd_t = ObjDecoupledImmUkf::xyz2ypd(vis[q].xyz);
            const double d_t = ypd_t[2];
            const double sd = 0.025 + 0.08 * std::abs(std::sin(vis[q].abs_da)) + 0.004 * d_t * d_t;
            const double sa = 0.03 + 0.03 * (d_t / 5.0) + 0.04 * std::sin(vis[q].abs_da) * std::sin(vis[q].abs_da);
            const double yb = ObjDecoupledImmUkf::wrap_rad(ypd_t[0] + 0.0025 * N01(rng));
            const double pb = ypd_t[1] + 0.0025 * N01(rng);
            const double db = std::max(0.4, d_t + sd * N01(rng));
            const double ab = ObjDecoupledImmUkf::wrap_rad(vis[q].yaw + sa * N01(rng));
            const double cp = std::cos(pb);
            ArmorObservation obs;
            obs.ypd = {yb, pb, db};
            obs.xyz = {db * cp * std::cos(yb), db * cp * std::sin(yb), db * std::sin(pb)};
            obs.yaw = ab;
            frames[k].push_back(obs);
        }
    }

    ObjDecoupledImmUkf obs(ImmUkfConfig{});
    double sq_ctr = 0.0, sq_om = 0.0, max_r_err = 0.0;
    int eval_cnt = 0;

    constexpr int kBenchRepeats = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < kBenchRepeats; ++rep) {
        obs.reset();
        for (int k = 0; k < n_steps; ++k) {
            const auto est = obs.step(dt, frames[k]);
            if (rep == 0 && k * dt >= 0.60 && k + 21 < n_steps) {
                const double ex = est.xc - gt_centers[k].x();
                const double ey = est.yc - gt_centers[k].y();
                sq_ctr += ex * ex + ey * ey;
                const double eo = est.omega - gt_omegas[k];
                sq_om += eo * eo;
                max_r_err = std::max(max_r_err, std::abs(est.r - r_gt));
                eval_cnt++;
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_per_step = total_us / static_cast<double>(kBenchRepeats * n_steps);

    std::printf("[C++ G5_ObjDecoupled_IMM_UKF Benchmark - step_maneuver]\n");
    std::printf("  CtrRMSE = %.1f mm | OmgRMSE = %.2f rad/s | rMaxErr = %.1f mm\n",
                std::sqrt(sq_ctr / eval_cnt) * 1000.0,
                std::sqrt(sq_om / eval_cnt),
                max_r_err * 1000.0);
    std::printf("  Latency = %.2f us/step (%.4f ms/step) over %d steps\n",
                us_per_step, us_per_step * 1e-3, kBenchRepeats * n_steps);
    return 0;
}
