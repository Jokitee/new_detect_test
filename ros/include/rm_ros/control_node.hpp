/*
================================================================================
 文件名：control_node.hpp
 功 能：[Node 5 - SRP] 火控解算与 50Hz PID TTL 串口通信节点
 职 责
 1. 管理 TTL 串口设备打开/关闭、50Hz 闭环 PID 发送线程及云台 RX 反馈时间同步。
 2. 在传统模式下，接收 `PoseArrayMsg` 并结合相机-IMU-枪口外参
 直接计算云台瞄准角。
 3. 在车体估计模式下，直接接收 `ObserverNode` 输出的标准 `AimCommandMsg` 并下发。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tav_pose/ttl_serial.hpp"

#include <string>

namespace rm::ros {

class ControlNode final : public tools::node::INode {
public:
    ControlNode(tools::cfg::CameraConfig cam_cfg, tools::cfg::RuntimeConfig rt_cfg);
    ~ControlNode() override { shutdown(); }

    std::string name() const override { return "ControlNode"; }
    bool init() override;
    void shutdown() override;
    bool is_ready() const noexcept override { return ready_; }

 /// 传统无车体估计模式：从当前帧 6DoF 位姿直接解算枪口偏转角
    AimCommandMsg compute_direct_aim(const PoseArrayMsg& poses) const;

 /// 将标准 AimCommandMsg 下发至 50Hz PID TTL 串口发送线程
    void dispatch_command(const AimCommandMsg& cmd);

 /// 查询最新及时间对齐后的云台 RX 反馈
    tav_pose::GimbalFeedback latest_feedback() const;
    tav_pose::GimbalFeedback feedback_at(TimePoint t) const;
    tav_pose::SerialTxStatus latest_tx_status() const;
    bool serial_open() const noexcept { return serial_.is_open() && !serial_.is_link_lost(); }
    std::string serial_device() const { return serial_.device_path(); }

    bool serial_enabled() const noexcept { return serial_enabled_; }

private:
    bool try_open_serial(bool log_on_fail);
    void ensure_serial_connected();

    tools::cfg::CameraConfig cam_cfg_;
    tools::cfg::RuntimeConfig rt_cfg_;
    tav_pose::TtlSerial serial_;
    bool ready_ = false;
    bool serial_enabled_ = false;
    bool auto_serial_ = false;
    TimePoint last_reconnect_attempt_{};
};

}  // namespace rm::ros

