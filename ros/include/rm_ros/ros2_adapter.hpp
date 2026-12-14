/*
================================================================================
 文件名：ros2_adapter.hpp
 功 能：可选 ROS2 (rclcpp) 原生话题桥接适配器
 说 明
 1. 当 RM_CFG_ENABLE_ROS2_BRIDGE == 1 时，自动创建标准 rclcpp::Node
 并将 AimCommandMsg 发布至标准 ROS2 话题 `/rm_vision/aim_command`
 。
 2. 当 RM_CFG_ENABLE_ROS2_BRIDGE == 0时，退化为零依赖空实现
 保证纯 xmake 环境下无需安装 ROS2 即可直接编译运行。
================================================================================
*/

#pragma once

#include "rm_ros/messages.hpp"
#include "tools/log.hpp"

#include <string>

#ifndef RM_CFG_ENABLE_ROS2_BRIDGE
#define RM_CFG_ENABLE_ROS2_BRIDGE 0
#endif

#if RM_CFG_ENABLE_ROS2_BRIDGE
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#endif

namespace rm::ros {

class Ros2Bridge {
public:
    bool init(int argc, char** argv, const std::string& node_name = "rm_vision_node") {
#if RM_CFG_ENABLE_ROS2_BRIDGE
        if (!rclcpp::ok()) {
            rclcpp::init(argc, argv);
        }
        node_ = std::make_shared<rclcpp::Node>(node_name);
        aim_pub_ = node_->create_publisher<geometry_msgs::msg::Vector3Stamped>(
            "/rm_vision/aim_command", rclcpp::SensorDataQoS());
        active_ = true;
        return true;
#else
        (void)argc;
        (void)argv;
        (void)node_name;
        active_ = false;
        return true;
#endif
    }

    void publish_aim(const AimCommandMsg& cmd) {
#if RM_CFG_ENABLE_ROS2_BRIDGE
        if (!active_ || !aim_pub_) return;
        geometry_msgs::msg::Vector3Stamped msg;
        msg.header.stamp = node_->get_clock()->now();
        msg.header.frame_id = cmd.observer_tag;
        msg.vector.x = cmd.has_world_setpoint ? cmd.world_yaw_deg : cmd.delta_yaw_deg;
        msg.vector.y = cmd.has_world_setpoint ? cmd.world_pitch_deg : cmd.delta_pitch_deg;
        msg.vector.z = cmd.valid ? (cmd.shoot ? 2.0 : 1.0) : 0.0;
        aim_pub_->publish(msg);
        rclcpp::spin_some(node_);
#else
        (void)cmd;
#endif
    }

    bool ok() const {
#if RM_CFG_ENABLE_ROS2_BRIDGE
        return !active_ || rclcpp::ok();
#else
        return true;
#endif
    }

    void shutdown() {
#if RM_CFG_ENABLE_ROS2_BRIDGE
        if (active_) {
            aim_pub_.reset();
            node_.reset();
            if (rclcpp::ok()) {
                rclcpp::shutdown();
            }
            active_ = false;
        }
#endif
    }

    bool is_active() const noexcept { return active_; }

private:
    bool active_ = false;
#if RM_CFG_ENABLE_ROS2_BRIDGE
    rclcpp::Node::SharedPtr node_;
    rclcpp::Publisher<geometry_msgs::msg::Vector3Stamped>::SharedPtr aim_pub_;
#endif
};

}  // namespace rm {
namespace ros

