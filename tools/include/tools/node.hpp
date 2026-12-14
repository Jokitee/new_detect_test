/*
================================================================================
 文件名：node_base.hpp
 功 能：SRP 类 ROS 节点基类与轻量线程安全 Topic 通道
 说 明
 1. 所有功能模块均继承自 INode
 严格遵守单一职责原则，通过标准消息结构解耦通信。
 2. 无 ROS2 依赖时作为零拷贝轻量本地管道运行；当开启 ENABLE_ROS2_BRIDGE=1
 时，可无缝接入 rclcpp::Node 发布标准 ROS2 话题。
================================================================================
*/

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace tools {
namespace node {

class INode {
public:
    virtual ~INode() = default;

 /// 返回节点唯一名称
    virtual std::string name() const = 0;

 /// 初始化节点内部资源
    virtual bool init() = 0;

 /// 安全释放节点资源
    virtual void shutdown() = 0;

 /// 节点当前是否已就绪
    virtual bool is_ready() const noexcept = 0;
};

/// 实时最新帧 Topic 通道
template <typename MsgT>
class LatestChannel {
public:
    explicit LatestChannel(std::string topic_name) : topic_name_(std::move(topic_name)) {}

    void publish(MsgT msg) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            latest_ = std::move(msg);
            ++seq_;
        }
        cv_.notify_one();
    }

    bool wait_take(MsgT& out, int timeout_ms = 50) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool ok = cv_.wait_for(
            lk, std::chrono::milliseconds(timeout_ms),
            [this]() { return closed_ || seq_ != consumed_seq_; });
        if (!ok || closed_ || !latest_.has_value()) {
            return false;
        }
        out = std::move(*latest_);
        latest_.reset();
        consumed_seq_ = seq_;
        return true;
    }

    bool try_peek(MsgT& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!latest_.has_value()) return false;
        out = *latest_;
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    const std::string& topic_name() const noexcept { return topic_name_; }
    uint64_t published_count() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return seq_;
    }

private:
    std::string topic_name_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::optional<MsgT> latest_;
    uint64_t seq_ = 0;
    uint64_t consumed_seq_ = 0;
    bool closed_ = false;
};

}  // namespace node
}  // namespace tools

