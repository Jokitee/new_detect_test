#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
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

struct PidAxisGains {
    double kp = 0.42;
    double ki = 0.05;
    double kd = 0.010;
    double i_zone_deg = 3.0;
    double i_max_deg = 1.0;
    double deadband_deg = 0.12;
    double max_out_deg = 30.0;
    double d_lpf_alpha = 1.0;
};

struct SerialPidConfig {
    int period_ms = 20;               // 20ms = 50 Hz TX loop matching 50 Hz RX feedback
    int target_timeout_ms = 250;      // Stop/zero TX if vision target hasn't updated within timeout
    double setpoint_lpf_alpha = 1.0;  // 1.0 = no setpoint LPF
    bool append_newline = false;
    bool zero_on_lost = false;
    PidAxisGains yaw{0.42, 0.05, 0.010, 3.0, 1.0, 0.12, 30.0, 1.0};
    PidAxisGains pitch{0.38, 0.00, 0.008, 2.0, 0.5, 0.12, 10.0, 1.0};
};

struct SerialAimTarget {
    bool valid = false;
    bool has_world_setpoint = false;  // true -> closed-loop (world_target - latest_fb) + PID
    double world_yaw_deg = 0.0;       // World yaw setpoint (deg, left +, right -)
    double world_pitch_deg = 0.0;     // World pitch setpoint (deg, down +, up -)
    double fallback_dyaw_deg = 0.0;   // Used only when no RX feedback has arrived yet
    double fallback_dpitch_deg = 0.0;
    std::chrono::steady_clock::time_point update_time{};
};

struct SerialTxStatus {
    bool running = false;
    bool tx_active = false;
    double cmd_dyaw_deg = 0.0;
    double cmd_dpitch_deg = 0.0;
    double err_yaw_deg = 0.0;
    double err_pitch_deg = 0.0;
    double tx_hz = 0.0;
    uint64_t tx_packets = 0;
};

class PidAxisState {
public:
    void reset();
    double step(double err_deg, bool has_meas, double meas_deg, double dt_s, const PidAxisGains& gains);

    static double wrap_deg_180(double deg);

private:
    double integral_ = 0.0;
    bool has_prev_meas_ = false;
    double prev_meas_deg_ = 0.0;
    double filt_d_meas_ = 0.0;
};

/// POSIX Linux USB-CDC virtual serial / TTL UART interface for receiving gimbal feedback
/// (`yaw  pitch *`) and transmitting aim deltas (`r <yaw_deg> <pitch_deg> #`).
/// Supports a dedicated closed-loop PID TX thread and DTR/RTS + disconnect detection.
class TtlSerial {
public:
    TtlSerial() = default;
    ~TtlSerial();

    TtlSerial(const TtlSerial&) = delete;
    TtlSerial& operator=(const TtlSerial&) = delete;

    /// Opens the given device path (e.g. "/dev/ttyACM0", "/dev/gimbal") at `baud`.
    /// Returns false without throwing if the device cannot be opened.
    bool open(const std::string& device_path, int baud = 115200, std::string* err_out = nullptr);

    /// Probes USB-CDC virtual serial first (/dev/gimbal, /dev/ttyACM*), then TTL UART (/dev/ttyUSB*, /dev/ttyAMA0).
    bool open_auto(int baud = 115200);

    void close();

    bool is_open() const noexcept { return fd_.load() >= 0; }
    bool is_link_lost() const noexcept { return link_lost_.load(); }
    const std::string& device_path() const noexcept { return device_path_; }
    int baud() const noexcept { return baud_; }

    /// Sends `r <yaw_deg> <pitch_deg> #` (optionally terminated with `\n`).
    bool send_aim_delta(double dyaw_deg, double dpitch_deg, bool append_newline = false);

    /// Start/stop dedicated fixed-rate (default 10ms = 100Hz) PID TX control thread.
    void start_pid_tx_loop(const SerialPidConfig& cfg);
    void stop_pid_tx_loop();

    /// Publish latest vision/tracker aiming target to the 10ms PID TX thread.
    void update_aim_target(const SerialAimTarget& target);

    /// Returns the most recently parsed `yaw  pitch *` packet.
    GimbalFeedback latest_feedback() const;

    /// Returns interpolated gimbal feedback aligned to `t` (for camera-exposure synchronization).
    GimbalFeedback feedback_at(std::chrono::steady_clock::time_point t) const;

    /// Returns latest 100Hz PID TX status for logging/HUD.
    SerialTxStatus latest_tx_status() const;

    /// Feed raw RX bytes directly (exposed for offline unit/protocol testing).
    void feed_rx_bytes_for_test(const std::string& chunk);

private:
    void rx_loop();
    void tx_pid_loop();
    void process_rx_bytes(const char* data, size_t len);
    bool try_parse_packet(const std::string& pkt, double& out_yaw, double& out_pitch);

    std::atomic<int> fd_{-1};
    std::atomic<bool> running_{false};
    std::atomic<bool> link_lost_{false};
    std::thread rx_thread_;

    std::atomic<bool> tx_running_{false};
    std::thread tx_thread_;
    SerialPidConfig pid_cfg_{};
    mutable std::mutex pid_cfg_mutex_;

    std::string device_path_;
    int baud_ = 115200;

    mutable std::mutex tx_mutex_;
    mutable std::mutex rx_mutex_;
    mutable std::mutex aim_mutex_;
    mutable std::mutex tx_status_mutex_;
    std::string rx_buf_;
    GimbalFeedback feedback_;
    std::deque<GimbalFeedback> rx_history_;
    SerialAimTarget aim_target_;
    SerialTxStatus tx_status_;
    PidAxisState pid_yaw_;
    PidAxisState pid_pitch_;
};

}  // namespace tav_pose

