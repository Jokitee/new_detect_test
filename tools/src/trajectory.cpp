#include "tools/trajectory.hpp"

#include <algorithm>
#include <cmath>

namespace tools
{
constexpr double g = 9.7833;

Trajectory::Trajectory(const double v0, const double d, const double h)
{
  auto a = g * d * d / (2 * v0 * v0);
  auto b = -d;
  auto c = a + h;
  auto delta = b * b - 4 * a * c;

  if (delta < 0) {
    unsolvable = true;
    return;
  }

  unsolvable = false;
  auto tan_pitch_1 = (-b + std::sqrt(delta)) / (2 * a);
  auto tan_pitch_2 = (-b - std::sqrt(delta)) / (2 * a);
  auto pitch_1 = std::atan(tan_pitch_1);
  auto pitch_2 = std::atan(tan_pitch_2);
  auto t_1 = d / (v0 * std::cos(pitch_1));
  auto t_2 = d / (v0 * std::cos(pitch_2));

  pitch = (t_1 < t_2) ? pitch_1 : pitch_2;
  fly_time = (t_1 < t_2) ? t_1 : t_2;
}

Trajectory Trajectory::solve_with_muzzle(
  const double v0, const double x, const double y, const double z, const double mx, const double my,
  const double mz, double & yaw_rad_out)
{
  const double r_xy = std::hypot(x, y);
  if (r_xy <= std::abs(my) + 1e-4) {
    Trajectory fail(v0, 1e-3, z);
    fail.unsolvable = true;
    fail.fly_time = 0.0;
    fail.pitch = 0.0;
    yaw_rad_out = 0.0;
    return fail;
  }

  yaw_rad_out = std::atan2(y, x);
  if (std::abs(my) > 1e-9) {
    yaw_rad_out -= std::asin(std::clamp(my / r_xy, -0.999999, 0.999999));
  }
  const double d_pivot = std::sqrt(std::max(1e-6, r_xy * r_xy - my * my));

  if (std::abs(mx) < 1e-9 && std::abs(mz) < 1e-9) {
    return Trajectory(v0, d_pivot, z);
  }

  double e = std::atan2(z - mz, std::max(1e-3, d_pivot - mx));
  Trajectory tr(v0, std::max(1e-3, d_pivot - mx), z - mz);
  for (int iter = 0; iter < 6; ++iter) {
    const double ce = std::cos(e);
    const double se = std::sin(e);
    const double d_eff = d_pivot - (mx * ce - mz * se);
    const double h_eff = z - (mx * se + mz * ce);
    if (d_eff <= 1e-3) {
      tr.unsolvable = true;
      return tr;
    }
    tr = Trajectory(v0, d_eff, h_eff);
    if (tr.unsolvable) return tr;
    if (std::abs(tr.pitch - e) < 1e-6) return tr;
    e = 0.75 * tr.pitch + 0.25 * e;
  }
  return tr;
}

}  // namespace tools