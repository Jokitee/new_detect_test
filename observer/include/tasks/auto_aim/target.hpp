#ifndef AUTO_AIM__TARGET_HPP
#define AUTO_AIM__TARGET_HPP

#include <Eigen/Dense>
#include <chrono>
#include <optional>
#include <queue>
#include <string>
#include <vector>

#ifndef RM_CFG_ENABLE_G5_IMM_UKF
#define RM_CFG_ENABLE_G5_IMM_UKF 1
#endif

#include "armor.hpp"
#if RM_CFG_ENABLE_G5_IMM_UKF
#include "observer/imm_ukf_observer.hpp"
#endif
#include "extended_kalman_filter.hpp"

namespace auto_aim
{

class Target
{
public:
  ArmorName name;
  ArmorType armor_type;
  ArmorPriority priority;
  bool jumped;
  int last_id;  // debug only

  Target() = default;
  Target(
    const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
    Eigen::VectorXd P0_dig);
  Target(double x, double vyaw, double radius, double h);

  void predict(std::chrono::steady_clock::time_point t);
  void predict(double dt);
  void update(const Armor & armor);
  void update_batch(const std::vector<Armor> & armors);
#if RM_CFG_ENABLE_G5_IMM_UKF
  void enable_imm_ukf(const Armor & init_armor, const sp_new::ImmUkfConfig & cfg);
  bool using_imm_ukf() const { return imm_ukf_.has_value(); }
  const std::optional<sp_new::ObjDecoupledImmUkf> & imm_ukf() const { return imm_ukf_; }
#else
  bool using_imm_ukf() const { return false; }
#endif

  Eigen::VectorXd ekf_x() const;
  const tools::ExtendedKalmanFilter & ekf() const;
  std::vector<Eigen::Vector4d> armor_xyza_list() const;

  bool diverged() const;

  bool convergened();

  bool isinit = false;

  bool checkinit();

private:
  int armor_num_;
  int switch_count_;
  int update_count_;

  bool is_switch_, is_converged_;

  tools::ExtendedKalmanFilter ekf_;
#if RM_CFG_ENABLE_G5_IMM_UKF
  std::optional<sp_new::ObjDecoupledImmUkf> imm_ukf_;
#endif
  std::chrono::steady_clock::time_point t_;

  void update_ypda(const Armor & armor, int id);  // yaw pitch distance angle

  Eigen::Vector3d h_armor_xyz(const Eigen::VectorXd & x, int id) const;
  Eigen::MatrixXd h_jacobian(const Eigen::VectorXd & x, int id) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__TARGET_HPP