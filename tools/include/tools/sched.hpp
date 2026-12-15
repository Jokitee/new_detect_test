/*
================================================================================
  文件名：sched.hpp
  功  能：系统调度与算力治理工具
================================================================================
*/

#pragma once

#include "tav_pose/gpu_accel.hpp"
#include <string>

#ifndef RM_CFG_ENABLE_THREAD_OPT
#define RM_CFG_ENABLE_THREAD_OPT 1
#endif
#ifndef RM_CFG_ENABLE_CPU_CORE_LIMIT
#define RM_CFG_ENABLE_CPU_CORE_LIMIT 0
#endif
#ifndef RM_CFG_MAX_CPU_CORES
#define RM_CFG_MAX_CPU_CORES 0
#endif
#ifndef RM_CFG_CPU_CORE_START_INDEX
#define RM_CFG_CPU_CORE_START_INDEX 0
#endif
#ifndef RM_CFG_ENABLE_GPU_ACCEL
#define RM_CFG_ENABLE_GPU_ACCEL 1
#endif
#ifndef RM_CFG_ENABLE_GPU_FORCE
#define RM_CFG_ENABLE_GPU_FORCE 0
#endif

namespace tools {
namespace sched {

struct Config {
    int enable_thread_opt = RM_CFG_ENABLE_THREAD_OPT;
    int enable_cpu_core_limit = RM_CFG_ENABLE_CPU_CORE_LIMIT;
    int max_cpu_cores = RM_CFG_MAX_CPU_CORES;
    int cpu_core_start_index = RM_CFG_CPU_CORE_START_INDEX;
    int enable_gpu_accel = RM_CFG_ENABLE_GPU_ACCEL;
    int enable_gpu_force = RM_CFG_ENABLE_GPU_FORCE;
};

struct Status {
    int host_logical_cores = 1;
    int applied_max_cores = 1;
    bool affinity_applied = false;
    bool thread_opt_active = false;
    tav_pose::GpuMode gpu_mode = tav_pose::GpuMode::Auto;
    std::string summary;
};

class Manager {
public:
    static Status apply_process_policy(const Config& cfg);
    static void configure_worker_thread(const std::string& thread_name,
                                        bool high_priority,
                                        int preferred_core_offset,
                                        const Config& cfg);
    static tav_pose::GpuMode resolve_gpu_mode(const Config& cfg) noexcept;
};

}  // namespace sched
}  // namespace tools
