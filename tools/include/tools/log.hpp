/*
================================================================================
  文件名：log.hpp
  功  能：全局统一英文诊断日志接口（整合 Warning / Error / Info）
  格  式：
      WARNING: <Object> + <Error Definition>
      ERROR:   <Object> + <Error Definition>
      INFO:    <Object> + <Message>
================================================================================
*/

#pragma once

#include <cstdint>
#include <string>

#ifndef RM_CFG_ENABLE_WARNING_LOG
#define RM_CFG_ENABLE_WARNING_LOG 1
#endif

namespace tools {
namespace log {

void set_enabled(bool enabled) noexcept;
bool is_enabled() noexcept;

void info(const std::string& object, const std::string& message);

void warn(const std::string& object,
          const std::string& error_def,
          const std::string& detail = "");

void warn_throttled(const std::string& object,
                    const std::string& error_def,
                    int interval_ms = 2000,
                    const std::string& detail = "");

void error(const std::string& object,
           const std::string& error_def,
           const std::string& detail = "");

uint64_t total_warnings() noexcept;
uint64_t total_errors() noexcept;

}  // namespace log
}  // namespace tools

#define RM_INFO(obj, msg) \
    ::tools::log::info((obj), (msg))

#define RM_ERR(obj, err_def) \
    ::tools::log::error((obj), (err_def))

#define RM_ERR_DETAIL(obj, err_def, detail_str) \
    ::tools::log::error((obj), (err_def), (detail_str))

#if RM_CFG_ENABLE_WARNING_LOG
#define RM_WARN(obj, err_def) \
    ::tools::log::warn((obj), (err_def))
#define RM_WARN_DETAIL(obj, err_def, detail_str) \
    ::tools::log::warn((obj), (err_def), (detail_str))
#define RM_WARN_THROTTLED(obj, err_def, interval_ms) \
    ::tools::log::warn_throttled((obj), (err_def), (interval_ms))
#define RM_WARN_THROTTLED_DETAIL(obj, err_def, interval_ms, detail_str) \
    ::tools::log::warn_throttled((obj), (err_def), (interval_ms), (detail_str))
#else
#define RM_WARN(obj, err_def) ((void)0)
#define RM_WARN_DETAIL(obj, err_def, detail_str) ((void)0)
#define RM_WARN_THROTTLED(obj, err_def, interval_ms) ((void)0)
#define RM_WARN_THROTTLED_DETAIL(obj, err_def, interval_ms, detail_str) ((void)0)
#endif

