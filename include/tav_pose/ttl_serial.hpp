#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace tav_pose {

struct GimbalFeedback {
    bool valid = false;
    double yaw_deg = 0.0;
    double pitch_deg = 0.0;
    uint64_t rx_packets = 0;
    std::chrono::steady_clock::time_point last_rx_time{};
};

/// POSIX Linux TTL UART interface for receiving gimbal feedback (`yaw  pitch *`)
/// and transmitting relative aim rotation deltas (`r <yaw_deg> <pitch_deg> #`).
class TtlSerial {
public:
    TtlSerial() = default;
    ~TtlSerial();

    TtlSerial(const TtlSerial&) = delete;
    TtlSerial& operator=(const TtlSerial&) = delete;

    /// Opens the given device path (e.g. "/dev/ttyUSB0") at `baud` (default 115200).
    /// Returns false without throwing if the device cannot be opened.
    bool open(const std::string& device_path, int baud = 115200, std::string* err_out = nullptr);

    /// Probes common Linux USB/UART paths (/dev/ttyUSB0, /dev/ttyACM0, /dev/ttyAMA0).
    bool open_auto(int baud = 115200);

    void close();

    bool is_open() const noexcept { return fd_.load() >= 0; }
    const std::string& device_path() const noexcept { return device_path_; }
    int baud() const noexcept { return baud_; }

    /// Sends `r <yaw_deg> <pitch_deg> #` (optionally terminated with `\n`).
    bool send_aim_delta(double dyaw_deg, double dpitch_deg, bool append_newline = false);

    /// Returns the most recently parsed `yaw  pitch *` packet.
    GimbalFeedback latest_feedback() const;

    /// Feed raw RX bytes directly (exposed for offline unit/protocol testing).
    void feed_rx_bytes_for_test(const std::string& chunk);

private:
    void rx_loop();
    void process_rx_bytes(const char* data, size_t len);
    bool try_parse_packet(const std::string& pkt, double& out_yaw, double& out_pitch);

    std::atomic<int> fd_{-1};
    std::atomic<bool> running_{false};
    std::thread rx_thread_;

    std::string device_path_;
    int baud_ = 115200;

    mutable std::mutex tx_mutex_;
    mutable std::mutex rx_mutex_;
    std::string rx_buf_;
    GimbalFeedback feedback_;
};

}  // namespace tav_pose

