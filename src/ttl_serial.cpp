#include "tav_pose/ttl_serial.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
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
    tty.c_cflag &= ~HUPCL;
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

#ifdef TIOCMBIS
    // Assert DTR/RTS so STM32 / USB-CDC virtual serial endpoints enable bidirectional data flow.
    int modem_bits = 0;
#ifdef TIOCM_DTR
    modem_bits |= TIOCM_DTR;
#endif
#ifdef TIOCM_RTS
    modem_bits |= TIOCM_RTS;
#endif
    if (modem_bits != 0) {
        (void)::ioctl(fd, TIOCMBIS, &modem_bits);
    }
#endif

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
    link_lost_.store(false);
    fd_.store(fd);
    running_.store(true);
    rx_thread_ = std::thread(&TtlSerial::rx_loop, this);
    return true;
#endif
}

bool TtlSerial::open_auto(int baud) {
    // Prioritize USB-CDC virtual serial ports (/dev/gimbal, /dev/ttyACM*) before TTL UARTs.
    std::vector<std::string> candidates = {
        "/dev/gimbal",
        "/dev/ttyACM0",
        "/dev/ttyACM1",
        "/dev/ttyACM2",
        "/dev/ttyACM3",
    };

#ifdef __linux__
    std::error_code ec;
    std::vector<std::string> extra_acm;
    for (const auto& entry : std::filesystem::directory_iterator(
             "/dev", std::filesystem::directory_options::skip_permission_denied, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind("ttyACM", 0) == 0) {
            const std::string full = entry.path().string();
            if (std::find(candidates.begin(), candidates.end(), full) == candidates.end()) {
                extra_acm.push_back(full);
            }
        }
    }
    std::sort(extra_acm.begin(), extra_acm.end());
    candidates.insert(candidates.end(), extra_acm.begin(), extra_acm.end());
#endif

    candidates.push_back("/dev/ttyUSB0");
    candidates.push_back("/dev/ttyUSB1");
    candidates.push_back("/dev/ttyAMA0");

    for (const auto& dev : candidates) {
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
    link_lost_.store(false);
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
    if (fd < 0 || link_lost_.load()) return false;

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
        if (errno == EIO || errno == ENODEV || errno == ENXIO || errno == EPIPE || errno == EBADF) {
            link_lost_.store(true);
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
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
            link_lost_.store(true);
            break;
        }
        if (pfd.revents & POLLIN) {
            const ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n > 0) {
                process_rx_bytes(buf, static_cast<size_t>(n));
            } else if (n == 0) {
                link_lost_.store(true);
                break;
            } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                link_lost_.store(true);
                break;
            }
        }
    }
#endif
}

}  // namespace tav_pose

