#include "imm_ukf_internal.hpp"

namespace sp_new {
using namespace imm_detail;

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



}  // namespace sp_new
