#ifndef TOOLS__TRAJECTORY_HPP
#define TOOLS__TRAJECTORY_HPP

namespace tools
{
struct Trajectory
{
  bool unsolvable;
  double fly_time;
  double pitch;  // 抬头为正

  // 不考虑空气阻力
  // v0 子弹初速度大小，单位：m/s
  // d 目标水平距离，单位：m
  // h 目标竖直高度，单位：m
  Trajectory(const double v0, const double d, const double h);

  // 带枪口偏置 t_muzzle2gimbal=(mx, my, mz) [m] 的迭代弹道求解（IMU/云台旋转中心为原点，FLU: X前 Y左 Z上）
  static Trajectory solve_with_muzzle(
    const double v0, const double x, const double y, const double z, const double mx,
    const double my, const double mz, double & yaw_rad_out);
};

}  // namespace tools

#endif  // TOOLS__TRAJECTORY_HPP