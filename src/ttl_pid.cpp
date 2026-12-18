#include "tav_pose/ttl_serial.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace tav_pose {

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

    while (tx_running_.load() && running_.load() && !link_lost_.load() && is_open()) {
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



}  // namespace tav_pose
