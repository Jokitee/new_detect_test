#include "tools/log.hpp"

#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <unordered_map>

namespace tools {
namespace log {
namespace {

std::atomic<bool> g_warn_enabled{RM_CFG_ENABLE_WARNING_LOG != 0};
std::atomic<uint64_t> g_warn_count{0};
std::atomic<uint64_t> g_err_count{0};
std::mutex g_log_mu;
std::unordered_map<std::string, std::chrono::steady_clock::time_point> g_last_warn;

}  // namespace

void set_enabled(bool enabled) noexcept {
    g_warn_enabled.store(enabled, std::memory_order_relaxed);
}

bool is_enabled() noexcept {
    return g_warn_enabled.load(std::memory_order_relaxed);
}

void info(const std::string& object, const std::string& message) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    std::cout << "INFO: " << object << " + " << message << '\n';
}

void warn(const std::string& object,
          const std::string& error_def,
          const std::string& detail) {
    g_warn_count.fetch_add(1, std::memory_order_relaxed);
    if (!g_warn_enabled.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (detail.empty()) {
        std::cerr << "WARNING: " << object << " + " << error_def << '\n';
    } else {
        std::cerr << "WARNING: " << object << " + " << error_def << " | " << detail << '\n';
    }
}

void warn_throttled(const std::string& object,
                    const std::string& error_def,
                    int interval_ms,
                    const std::string& detail) {
    const auto now = std::chrono::steady_clock::now();
    const std::string key = object + " + " + error_def;
    {
        std::lock_guard<std::mutex> lk(g_log_mu);
        auto it = g_last_warn.find(key);
        if (it != g_last_warn.end()) {
            const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second).count();
            if (dt < interval_ms) return;
        }
        g_last_warn[key] = now;
    }
    warn(object, error_def, detail);
}

void error(const std::string& object,
           const std::string& error_def,
           const std::string& detail) {
    g_err_count.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_log_mu);
    if (detail.empty()) {
        std::cerr << "ERROR: " << object << " + " << error_def << '\n';
    } else {
        std::cerr << "ERROR: " << object << " + " << error_def << " | " << detail << '\n';
    }
}

uint64_t total_warnings() noexcept {
    return g_warn_count.load(std::memory_order_relaxed);
}

uint64_t total_errors() noexcept {
    return g_err_count.load(std::memory_order_relaxed);
}

}  // namespace log
}  // namespace tools

