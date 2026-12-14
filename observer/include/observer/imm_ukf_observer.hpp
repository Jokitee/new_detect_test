#pragma once

#include <Eigen/Dense>
#include <array>
#include <vector>

namespace sp_new {

struct ArmorObservation {
    Eigen::Vector3d ypd = Eigen::Vector3d::Zero();  // [yaw_b, pitch_b, dist] in world frame
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();  // [x, y, z] in world frame
    double yaw = 0.0;                               // armor plate world yaw (rad)
};

struct ImmUkfConfig {
    // M1 steady CV-Spin process noise PSDs
    double nu1_steady = 2.0;
    double nu2_steady = 8.0;
    double nu_z = 5.0;

    // M2 Singer maneuver parameters
    double tau_xy = 0.28;
    double sigma_a_xy = 4.8;
    double tau_theta = 0.30;
    double sigma_alpha = 16.0;

    // Continuous-time Markov dwell times (s)
    double tau_stay_1 = 0.50;
    double tau_stay_2 = 0.40;

    // Soft geometry freeze & physical bounds
    double theta_mu = 0.55;
    double theta_alpha_deg = 56.0;
    double r_init = 0.20;
    double r_min = 0.12;
    double r_max = 0.42;

    // Target rigid-body topology
    int armor_num = 4;
    bool fixed_geometry = false;  // true for Outpost / Base with known constant radius
};

struct ImmUkfEstimate {
    double xc = 0.0, vx = 0.0, ax = 0.0;
    double yc = 0.0, vy = 0.0, ay = 0.0;
    double zc = 0.0, vz = 0.0;
    double theta = 0.0, omega = 0.0, alpha_w = 0.0;
    double r = 0.20, l = 0.0, h = 0.0;

    double mu_maneuver = 0.25;
    double nis = 0.0;
    double geom_gamma = 1.0;
    double g_pos = 0.55;
    double g_rot = 0.55;
    bool jumped = false;
    bool geom_frozen = false;
    int update_count = 0;

    Eigen::Matrix<double, 11, 1> to_11d() const {
        Eigen::Matrix<double, 11, 1> x11;
        x11 << xc, vx, yc, vy, zc, vz, theta, omega, r, l, h;
        return x11;
    }
};

struct PredictedState {
    double xc = 0.0, yc = 0.0, zc = 0.0;
    double theta = 0.0, omega = 0.0;
    double r = 0.20, l = 0.0, h = 0.0;
};

/// Fixed-size C++17 Eigen implementation of G5_ObjDecoupled_IMM_UKF:
/// - 2-Model IMM: M1 (11D CV: 8D kinematics + 3D geom) + M2 (14D Singer: 11D kinematics + 3D geom)
/// - Object-decoupled rigid geometry synchronization (no cross-model dg*dg^T inflation)
/// - 7D Observation-Subspace UKF (15 sigma points + exact LLT conditional cross-covariance P_bz)
/// - Single-pass stacked multi-armor update (4D for 1 plate, 8D for 2 simultaneous plates)
/// - Translational / rotational channel-decoupled Singer Q modulation (g_pos, g_rot)
/// - Fast-path Huber outlier variance inflation (chi2_4(0.99) = 13.277) + 56 deg soft geometry damping
class ObjDecoupledImmUkf {
public:
    using Vec4  = Eigen::Matrix<double, 4, 1>;
    using Mat4  = Eigen::Matrix<double, 4, 4>;
    using Vec7  = Eigen::Matrix<double, 7, 1>;
    using Mat7  = Eigen::Matrix<double, 7, 7>;
    using Vec8  = Eigen::Matrix<double, 8, 1>;
    using Mat8  = Eigen::Matrix<double, 8, 8>;
    using Vec11 = Eigen::Matrix<double, 11, 1>;
    using Mat11 = Eigen::Matrix<double, 11, 11>;
    using Vec14 = Eigen::Matrix<double, 14, 1>;
    using Mat14 = Eigen::Matrix<double, 14, 14>;

    explicit ObjDecoupledImmUkf(const ImmUkfConfig& cfg = ImmUkfConfig{});

    void reset();
    void configure(const ImmUkfConfig& cfg);

    /// Initialize from the first observed armor plate.
    void init_from_obs(const ArmorObservation& obs);

    /// Perform IMM mixing + linear time prediction over dt (seconds).
    void predict(double dt);

    /// Perform stacked measurement update for 1 or 2 simultaneous armor observations.
    void update_batch(const std::vector<ArmorObservation>& obs_list);

    /// Convenience combined predict + stacked update step.
    ImmUkfEstimate step(double dt, const std::vector<ArmorObservation>& obs_list);

    /// Pure MMSE open-loop forward prediction over lead time dt_lead (does NOT mutate filter state).
    PredictedState predict_future(double dt_lead) const;

    /// Apply open-loop MMSE prediction in-place (for Aimer target-copy flight-time iterations).
    void predict_future_inplace(double dt_lead);

    ImmUkfEstimate estimate() const;
    Vec11 state_11d() const;
    std::vector<Eigen::Vector4d> armor_xyza_list() const;
    Eigen::Vector3d h_armor_xyz(const Vec14& x, int armor_id) const;

    bool initialized() const { return initialized_; }
    bool jumped() const { return jumped_; }
    bool diverged() const;
    int update_count() const { return update_count_; }
    double last_nis() const { return last_nis_; }
    int last_meas_dim() const { return last_meas_dim_; }
    bool last_nis_failed() const { return last_nis_failed_; }
    const ImmUkfConfig& config() const { return cfg_; }

    // Math primitives exposed for unit tests / benchmarks
    static double wrap_rad(double angle);
    static Eigen::Vector3d xyz2ypd(const Eigen::Vector3d& xyz);
    static Mat4 compute_calibrated_R(const Eigen::Vector3d& xyz_obs, double yaw_obs);
    static void cv_block(double dt, double nu, Eigen::Matrix2d& F, Eigen::Matrix2d& Q);
    static void singer_block(double dt, double alpha, double sigma_a,
                             Eigen::Matrix3d& F, Eigen::Matrix3d& Q);

    // Exposed for Subspace-vs-Full UKF numerical equivalence self-test
    static void subspace_ukf_4d(
        const Vec14& x_prior, const Mat14& P_prior,
        int armor_id, int armor_num,
        Vec4& z_mean, Mat4& S_pred, Eigen::Matrix<double, 14, 4>& P_xz);

private:
    static constexpr std::array<int, 7>  kIdxA1 = {0, 2, 4, 6, 8, 9, 10};
    static constexpr std::array<int, 4>  kIdxB1 = {1, 3, 5, 7};
    static constexpr std::array<int, 7>  kIdxA2 = {0, 3, 6, 8, 11, 12, 13};
    static constexpr std::array<int, 7>  kIdxB2 = {1, 2, 4, 5, 7, 9, 10};
    static constexpr std::array<int, 11> kIdx11In14 = {0, 1, 3, 4, 6, 7, 8, 9, 11, 12, 13};

    ImmUkfConfig cfg_;
    double alpha_xy_ = 1.0 / 0.28;
    double alpha_theta_ = 1.0 / 0.30;
    double theta_alpha_rad_ = 56.0 * 3.14159265358979323846 / 180.0;

    bool initialized_ = false;
    bool jumped_ = false;
    bool last_geom_frozen_ = false;
    bool last_nis_failed_ = false;
    int update_count_ = 0;
    int last_meas_dim_ = 4;

    Vec11 x1_ = Vec11::Zero();
    Mat11 P1_ = Mat11::Identity();
    Vec14 x2_ = Vec14::Zero();
    Mat14 P2_ = Mat14::Identity();
    Vec14 x_mix_ = Vec14::Zero();

    Eigen::Vector2d mu_{0.75, 0.25};
    Eigen::Vector2d c_bar_{0.75, 0.25};

    double g_pos_ = 0.55;
    double g_rot_ = 0.55;
    double last_nis_ = 0.0;
    double last_geom_gamma_ = 1.0;

    void build_FQ1(double dt, Mat11& F, Mat11& Q) const;
    void build_FQ2(double dt, Mat14& F, Mat14& Q) const;
    void fuse_mix();
    void clamp_geom(double& r, double& l) const;
    int match_single_armor(const ArmorObservation& obs) const;
    std::array<int, 2> match_two_armors(const ArmorObservation& obs0,
                                        const ArmorObservation& obs1) const;

    void update_1plate(const ArmorObservation& obs, int aid);
    void update_2plates(const ArmorObservation& obs0, const ArmorObservation& obs1,
                        int aid0, int aid1);
    void finalize_imm_and_update_common(
        int m_vis, double nis1, double nis2, double det1, double det2,
        double e_pos, double e_rot, double max_da, double& gamma_g_out);
};

}  // namespace sp_new

