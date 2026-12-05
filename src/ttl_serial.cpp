#include "tav_pose/ttl_serial.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace tav_pose {
namespace {

#ifdef __linux__
speed_t baud_to_speed(int baud) {
    switch (baud) {
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        case 460800: return B460800;
        case 921600: return B921600;
        default: return B0;
    }
}
#endif

}  // namespace

TtlSerial::~TtlSerial() {
    close();
}

bool TtlSerial::open(const std::string& device_path, int baud, std::string* err_out) {
    close();
#ifndef __linux__
    (void)device_path;
    (void)baud;
    if (err_out) *err_out = "POSIX termios TTL serial is only supported on Linux";
    return false;
#else
    if (device_path.empty()) {
        if (err_out) *err_out = "Empty serial device path";
        return false;
    }
    const speed_t spd = baud_to_speed(baud);
    if (spd == B0) {
        if (err_out) *err_out = "Unsupported baud rate: " + std::to_string(baud);
        return false;
    }

    const int fd = ::open(device_path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0) {
        if (err_out) *err_out = std::strerror(errno);
        return false;
    }

    struct termios tty {};
    if (::tcgetattr(fd, &tty) != 0) {
        if (err_out) *err_out = std::strerror(errno);
        ::close(fd);
        return false;
    }

    ::cfmakeraw(&tty);
    ::cfsetispeed(&tty, spd);
    ::cfsetospeed(&tty, spd);

    tty.c_cflag &= ~PARENB;
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CSIZE;
    tty.c_cflag |= CS8;
#ifdef CRTSCTS
    tty.c_cflag &= ~CRTSCTS;
#endif
    tty.c_cflag |= (CLOCAL | CREAD);

    tty.c_iflag &= ~(IXON | IXOFF | IXANY);
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 0;

    if (::tcsetattr(fd, TCSANOW, &tty) != 0) {
        if (err_out) *err_out = std::strerror(errno);
        ::close(fd);
        return false;
    }
    ::tcflush(fd, TCIOFLUSH);

    device_path_ = device_path;
    baud_ = baud;
    {
        std::lock_guard<std::mutex> lk(rx_mutex_);
        rx_buf_.clear();
        feedback_ = GimbalFeedback{};
        rx_history_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(aim_mutex_);
        aim_target_ = SerialAimTarget{};
    }
    {
        std::lock_guard<std::mutex> lk(tx_status_mutex_);
        tx_status_ = SerialTxStatus{};
    }
    pid_yaw_.reset();
    pid_pitch_.reset();
    fd_.store(fd);
    running_.store(true);
    rx_thread_ = std::thread(&TtlSerial::rx_loop, this);
    return true;
#endif
}

bool TtlSerial::open_auto(int baud) {
    static const char* kCandidates[] = {
        "/dev/ttyUSB0",
        "/dev/ttyUSB1",
        "/dev/ttyACM0",
        "/dev/ttyACM1",
        "/dev/ttyAMA0",
    };
    for (const char* dev : kCandidates) {
        if (open(dev, baud, nullptr)) {
            return true;
        }
    }
    return false;
}

void TtlSerial::close() {
    stop_pid_tx_loop();
    running_.store(false);
    const int fd = fd_.exchange(-1);
    if (rx_thread_.joinable()) {
        rx_thread_.join();
    }
#ifdef __linux__
    if (fd >= 0) {
        ::close(fd);
    }
#else
    (void)fd;
#endif
}

bool TtlSerial::send_aim_delta(double dyaw_deg, double dpitch_deg, bool append_newline) {
    if (!std::isfinite(dyaw_deg) || !std::isfinite(dpitch_deg)) return false;
#ifndef __linux__
    (void)append_newline;
    return false;
#else
    const int fd = fd_.load();
    if (fd < 0) return false;

    char msg[64];
    const int n = std::snprintf(
        msg, sizeof(msg),
        append_newline ? "r %.2f %.2f #\n" : "r %.2f %.2f #",
        dyaw_deg, dpitch_deg);
    if (n <= 0 || n >= static_cast<int>(sizeof(msg))) return false;

    std::lock_guard<std::mutex> lk(tx_mutex_);
    size_t sent = 0;
    while (sent < static_cast<size_t>(n)) {
        const ssize_t w = ::write(fd, msg + sent, static_cast<size_t>(n) - sent);
        if (w > 0) {
            sent += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            struct pollfd pfd {fd, POLLOUT, 0};
            if (::poll(&pfd, 1, 5) <= 0) break;
            continue;
        }
        return false;
    }
    return sent == static_cast<size_t>(n);
#endif
}

GimbalFeedback TtlSerial::latest_feedback() const {
    std::lock_guard<std::mutex> lk(rx_mutex_);
    return feedback_;
}

GimbalFeedback TtlSerial::feedback_at(std::chrono::steady_clock::time_point t) const {
    std::lock_guard<std::mutex> lk(rx_mutex_);
    if (rx_history_.empty()) return feedback_;
    if (t <= rx_history_.front().last_rx_time) return rx_history_.front();
    if (t >= rx_history_.back().last_rx_time) return rx_history_.back();

    for (size_t i = 1; i < rx_history_.size(); ++i) {
        const auto& a = rx_history_[i - 1];
        const auto& b = rx_history_[i];
        if (t <= b.last_rx_time) {
            const double span =
                std::chrono::duration<double>(b.last_rx_time - a.last_rx_time).count();
            if (span <= 1e-6) return b;
            const double u = std::clamp(
                std::chrono::duration<double>(t - a.last_rx_time).count() / span, 0.0, 1.0);
            GimbalFeedback out = b;
            out.yaw_deg = PidAxisState::wrap_deg_180(
                a.yaw_deg + u * PidAxisState::wrap_deg_180(b.yaw_deg - a.yaw_deg));
            out.pitch_deg = a.pitch_deg + u * (b.pitch_deg - a.pitch_deg);
            out.last_rx_time = t;
            return out;
        }
    }
    return rx_history_.back();
}

void TtlSerial::feed_rx_bytes_for_test(const std::string& chunk) {
    process_rx_bytes(chunk.data(), chunk.size());
}

bool TtlSerial::try_parse_packet(const std::string& pkt, double& out_yaw, double& out_pitch) {
    const char* p = pkt.c_str();
    const char* end = p + pkt.size();

    auto skip_to_number = [&](const char*& cur) -> bool {
        while (cur < end) {
            const unsigned char uc = static_cast<unsigned char>(*cur);
            if (std::isdigit(uc)) return true;
            if ((*cur == '+' || *cur == '-' || *cur == '.') &&
                (cur + 1 < end) &&
                (std::isdigit(static_cast<unsigned char>(cur[1])) || cur[1] == '.')) {
                return true;
            }
            ++cur;
        }
        return false;
    };

    if (!skip_to_number(p)) return false;
    char* next1 = nullptr;
    const double y = std::strtod(p, &next1);
    if (next1 == p || !std::isfinite(y)) return false;

    p = next1;
    if (!skip_to_number(p)) return false;
    char* next2 = nullptr;
    const double pt = std::strtod(p, &next2);
    if (next2 == p || !std::isfinite(pt)) return false;

    out_yaw = y;
    out_pitch = pt;
    return true;
}

void TtlSerial::process_rx_bytes(const char* data, size_t len) {
    if (!data || len == 0) return;

    std::lock_guard<std::mutex> lk(rx_mutex_);
    rx_buf_.append(data, len);
    if (rx_buf_.size() > 1024) {
        rx_buf_.erase(0, rx_buf_.size() - 512);
    }

    for (;;) {
        const size_t star = rx_buf_.find('*');
        if (star == std::string::npos) break;

        const std::string pkt = rx_buf_.substr(0, star);
        rx_buf_.erase(0, star + 1);

        double yaw_deg = 0.0;
        double pitch_deg = 0.0;
        if (try_parse_packet(pkt, yaw_deg, pitch_deg)) {
            feedback_.valid = true;
            feedback_.yaw_deg = yaw_deg;
            feedback_.pitch_deg = pitch_deg;
            feedback_.rx_packets += 1;
            feedback_.last_rx_time = std::chrono::steady_clock::now();
            rx_history_.push_back(feedback_);
            while (rx_history_.size() > 64) {
                rx_history_.pop_front();
            }
        }
    }
}

void PidAxisState::reset() {
    integral_ = 0.0;
    has_prev_meas_ = false;
    prev_meas_deg_ = 0.0;
    filt_d_meas_ = 0.0;
}

double PidAxisState::wrap_deg_180(double deg) {
    while (deg > 180.0) deg -= 360.0;
    while (deg <= -180.0) deg += 360.0;
    return deg;
}

double PidAxisState::step(double err_deg,
                          bool has_meas,
                          double meas_deg,
                          double dt_s,
                          const PidAxisGains& gains) {
    if (!std::isfinite(err_deg)) return 0.0;
    if (!std::isfinite(dt_s) || dt_s <= 1e-4 || dt_s > 0.5) dt_s = 0.02;

    const double eff_err = (std::abs(err_deg) < gains.deadband_deg) ? 0.0 : err_deg;
    const double p_term = gains.kp * eff_err;

    double i_term = 0.0;
    if (gains.ki > 0.0 && has_meas) {
        if (std::abs(err_deg) <= gains.i_zone_deg) {
            integral_ += eff_err * dt_s;
            i_term = std::clamp(gains.ki * integral_, -gains.i_max_deg, gains.i_max_deg);
            integral_ = i_term / gains.ki;
        } else {
            integral_ *= 0.90;
            i_term = std::clamp(gains.ki * integral_, -gains.i_max_deg, gains.i_max_deg);
        }
    } else {
        integral_ = 0.0;
    }

    double d_term = 0.0;
    if (has_meas && std::isfinite(meas_deg)) {
        if (!has_prev_meas_) {
            prev_meas_deg_ = meas_deg;
            filt_d_meas_ = 0.0;
            has_prev_meas_ = true;
        } else {
            const double d_meas = wrap_deg_180(meas_deg - prev_meas_deg_);
            prev_meas_deg_ = meas_deg;
            const double meas_rate = std::clamp(d_meas / dt_s, -1000.0, 1000.0);
            const double alpha = std::clamp(gains.d_lpf_alpha, 0.0, 1.0);
            filt_d_meas_ = alpha * meas_rate + (1.0 - alpha) * filt_d_meas_;
            d_term = -gains.kd * filt_d_meas_;
        }
    } else {
        has_prev_meas_ = false;
        filt_d_meas_ = 0.0;
    }

    const double u = std::clamp(p_term + i_term + d_term,
                                -gains.max_out_deg, gains.max_out_deg);
    if (std::abs(err_deg) < gains.deadband_deg) {
        integral_ *= 0.90;
        return 0.0;
    }
    return u;
}

void TtlSerial::start_pid_tx_loop(const SerialPidConfig& cfg) {
    stop_pid_tx_loop();
    {
        std::lock_guard<std::mutex> lk(pid_cfg_mutex_);
        pid_cfg_ = cfg;
        if (pid_cfg_.period_ms < 2) pid_cfg_.period_ms = 2;
        if (pid_cfg_.target_timeout_ms < 20) pid_cfg_.target_timeout_ms = 20;
    }
    pid_yaw_.reset();
    pid_pitch_.reset();
    if (!is_open()) return;
    {
        std::lock_guard<std::mutex> lk(tx_status_mutex_);
        tx_status_ = SerialTxStatus{};
        tx_status_.running = true;
    }
    tx_running_.store(true);
    tx_thread_ = std::thread(&TtlSerial::tx_pid_loop, this);
}

void TtlSerial::stop_pid_tx_loop() {
    tx_running_.store(false);
    if (tx_thread_.joinable()) {
        tx_thread_.join();
    }
    std::lock_guard<std::mutex> lk(tx_status_mutex_);
    tx_status_.running = false;
    tx_status_.tx_active = false;
}

void TtlSerial::update_aim_target(const SerialAimTarget& target) {
    std::lock_guard<std::mutex> lk(aim_mutex_);
    aim_target_ = target;
    if (aim_target_.update_time == std::chrono::steady_clock::time_point{}) {
        aim_target_.update_time = std::chrono::steady_clock::now();
    }
}

SerialTxStatus TtlSerial::latest_tx_status() const {
    std::lock_guard<std::mutex> lk(tx_status_mutex_);
    return tx_status_;
}

void TtlSerial::tx_pid_loop() {
    SerialPidConfig cfg;
    {
        std::lock_guard<std::mutex> lk(pid_cfg_mutex_);
        cfg = pid_cfg_;
    }

    const auto period = std::chrono::milliseconds(cfg.period_ms);
    const double sp_alpha = std::clamp(cfg.setpoint_lpf_alpha, 0.05, 1.0);
    auto next_tick = std::chrono::steady_clock::now() + period;
    auto prev_step = std::chrono::steady_clock::now();
    double ema_hz = 1000.0 / cfg.period_ms;

    bool has_filt_sp = false;
    double filt_world_yaw_deg = 0.0;
    double filt_world_pitch_deg = 0.0;
    std::chrono::steady_clock::time_point last_sp_time{};

    while (tx_running_.load() && running_.load() && is_open()) {
        std::this_thread::sleep_until(next_tick);
        if (!tx_running_.load() || !running_.load() || !is_open()) break;

        const auto now = std::chrono::steady_clock::now();
        double dt_s = std::chrono::duration<double>(now - prev_step).count();
        prev_step = now;
        if (dt_s <= 1e-4) dt_s = cfg.period_ms * 1e-3;
        ema_hz = 0.90 * ema_hz + 0.10 * (1.0 / dt_s);

        // Catch up cleanly without burst backlog if thread was delayed.
        next_tick += period;
        if (next_tick < now) {
            next_tick = now + period;
        }

        SerialAimTarget tgt;
        {
            std::lock_guard<std::mutex> lk(aim_mutex_);
            tgt = aim_target_;
        }
        const GimbalFeedback fb = latest_feedback();

        const double age_ms =
            tgt.valid ? std::chrono::duration<double, std::milli>(now - tgt.update_time).count() : 1e9;
        const bool target_fresh = tgt.valid && (age_ms <= static_cast<double>(cfg.target_timeout_ms));

        bool sent_ok = false;
        bool tx_active = false;
        double cmd_yaw = 0.0;
        double cmd_pitch = 0.0;
        double err_yaw = 0.0;
        double err_pitch = 0.0;

        if (target_fresh) {
            if (fb.valid && tgt.has_world_setpoint) {
                if (sp_alpha >= 0.999) {
                    filt_world_yaw_deg = tgt.world_yaw_deg;
                    filt_world_pitch_deg = tgt.world_pitch_deg;
                    last_sp_time = tgt.update_time;
                    has_filt_sp = true;
                } else if (!has_filt_sp) {
                    filt_world_yaw_deg = tgt.world_yaw_deg;
                    filt_world_pitch_deg = tgt.world_pitch_deg;
                    last_sp_time = tgt.update_time;
                    has_filt_sp = true;
                } else if (tgt.update_time != last_sp_time) {
                    filt_world_yaw_deg = PidAxisState::wrap_deg_180(
                        filt_world_yaw_deg +
                        sp_alpha * PidAxisState::wrap_deg_180(tgt.world_yaw_deg - filt_world_yaw_deg));
                    filt_world_pitch_deg += sp_alpha * (tgt.world_pitch_deg - filt_world_pitch_deg);
                    last_sp_time = tgt.update_time;
                }
                err_yaw = PidAxisState::wrap_deg_180(filt_world_yaw_deg - fb.yaw_deg);
                err_pitch = filt_world_pitch_deg - fb.pitch_deg;
                cmd_yaw = pid_yaw_.step(err_yaw, true, fb.yaw_deg, dt_s, cfg.yaw);
                cmd_pitch = pid_pitch_.step(err_pitch, true, fb.pitch_deg, dt_s, cfg.pitch);
            } else {
                has_filt_sp = false;
                err_yaw = tgt.fallback_dyaw_deg;
                err_pitch = tgt.fallback_dpitch_deg;
                cmd_yaw = pid_yaw_.step(err_yaw, false, 0.0, dt_s, cfg.yaw);
                cmd_pitch = pid_pitch_.step(err_pitch, false, 0.0, dt_s, cfg.pitch);
            }
            sent_ok = send_aim_delta(cmd_yaw, cmd_pitch, cfg.append_newline);
            tx_active = sent_ok;
        } else {
            has_filt_sp = false;
            pid_yaw_.reset();
            pid_pitch_.reset();
            if (cfg.zero_on_lost) {
                sent_ok = send_aim_delta(0.0, 0.0, cfg.append_newline);
                tx_active = sent_ok;
            }
        }

        {
            std::lock_guard<std::mutex> lk(tx_status_mutex_);
            tx_status_.running = true;
            tx_status_.tx_active = tx_active;
            tx_status_.cmd_dyaw_deg = cmd_yaw;
            tx_status_.cmd_dpitch_deg = cmd_pitch;
            tx_status_.err_yaw_deg = err_yaw;
            tx_status_.err_pitch_deg = err_pitch;
            tx_status_.tx_hz = ema_hz;
            if (sent_ok) tx_status_.tx_packets += 1;
        }
    }
}

void TtlSerial::rx_loop() {
#ifdef __linux__
    char buf[256];
    while (running_.load()) {
        const int fd = fd_.load();
        if (fd < 0) break;

        struct pollfd pfd {fd, POLLIN, 0};
        const int rc = ::poll(&pfd, 1, 20);
        if (rc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (rc == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
        if (pfd.revents & POLLIN) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                process_rx_bytes(buf, static_cast<size_t>(n));
            } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                break;
            }
        }
    }
#endif
}

}  // namespace tav_pose

