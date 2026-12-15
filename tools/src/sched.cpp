#include "tools/sched.hpp"
#include "tools/log.hpp"

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <thread>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace tools {
namespace sched {

tav_pose::GpuMode Manager::resolve_gpu_mode(const Config& cfg) noexcept {
    if (cfg.enable_gpu_accel == 0) {
        return tav_pose::GpuMode::Off;
    }
    return (cfg.enable_gpu_force != 0) ? tav_pose::GpuMode::ForceOn : tav_pose::GpuMode::Auto;
}

Status Manager::apply_process_policy(const Config& cfg) {
    Status st;
    const unsigned hw = std::thread::hardware_concurrency();
    st.host_logical_cores = static_cast<int>(hw > 0 ? hw : 1);
    st.thread_opt_active = (cfg.enable_thread_opt != 0);
    st.gpu_mode = resolve_gpu_mode(cfg);

    int target_cores = st.host_logical_cores;
    if (cfg.enable_cpu_core_limit != 0) {
        if (cfg.max_cpu_cores < 0) {
            RM_WARN_DETAIL("SystemScheduler", "Invalid max_cpu_cores configuration",
                              "fallback to all host cores");
            target_cores = st.host_logical_cores;
        } else if (cfg.max_cpu_cores == 0) {
            target_cores = st.host_logical_cores;
        } else if (cfg.max_cpu_cores > st.host_logical_cores) {
            RM_WARN_DETAIL("SystemScheduler", "Requested CPU core limit exceeds host cores",
                              "requested=" + std::to_string(cfg.max_cpu_cores) +
                                  ", host=" + std::to_string(st.host_logical_cores));
            target_cores = st.host_logical_cores;
        } else {
            target_cores = cfg.max_cpu_cores;
        }
    }
    st.applied_max_cores = target_cores;

    // 限制或释放 OpenCV 并行线程池（默认不限核，释放全部逻辑核心用于检测与位姿并行）
    if (cfg.enable_cpu_core_limit != 0) {
        cv::setNumThreads(target_cores);
    } else if (st.thread_opt_active) {
        cv::setNumThreads(st.host_logical_cores);
    } else {
        cv::setNumThreads(1);
    }

#ifdef __linux__
    const int omp_threads = (cfg.enable_cpu_core_limit != 0)
                                ? target_cores
                                : (st.thread_opt_active ? st.host_logical_cores : 1);
    ::setenv("OMP_NUM_THREADS", std::to_string(omp_threads).c_str(), 1);
    ::setenv("OPENBLAS_NUM_THREADS", "1", 1);

    if (cfg.enable_cpu_core_limit != 0) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        const int start_idx = std::clamp(cfg.cpu_core_start_index, 0, st.host_logical_cores - 1);
        for (int i = 0; i < target_cores; ++i) {
            const int core_id = (start_idx + i) % st.host_logical_cores;
            CPU_SET(core_id, &mask);
        }
        if (::sched_setaffinity(0, sizeof(mask), &mask) == 0) {
            st.affinity_applied = true;
        } else {
            RM_WARN("SystemScheduler", "Failed to apply process CPU affinity mask");
        }
    }
#else
    if (cfg.enable_cpu_core_limit != 0) {
        RM_WARN("SystemScheduler", "CPU affinity binding unsupported on non-Linux platform");
    }
#endif

    std::ostringstream oss;
    oss << "thread_opt=" << (st.thread_opt_active ? 1 : 0)
        << ", core_limit=" << (cfg.enable_cpu_core_limit != 0 ? 1 : 0)
        << " (" << st.applied_max_cores << "/" << st.host_logical_cores << " cores"
        << (st.affinity_applied ? ", pinned" : "") << ")"
        << ", gpu="
        << (st.gpu_mode == tav_pose::GpuMode::Off
                ? "OFF"
                : (st.gpu_mode == tav_pose::GpuMode::ForceOn ? "FORCE_ON" : "AUTO"));
    st.summary = oss.str();
    return st;
}

void Manager::configure_worker_thread(const std::string& thread_name,
                                      bool high_priority,
                                      int preferred_core_offset,
                                      const Config& cfg) {
    if (cfg.enable_thread_opt == 0) {
        return;
    }

#ifdef __linux__
    const unsigned hw = std::thread::hardware_concurrency();
    const int host_cores = static_cast<int>(hw > 0 ? hw : 1);
    const bool limit_cores = (cfg.enable_cpu_core_limit != 0);
    const int pool_size =
        (limit_cores && cfg.max_cpu_cores > 0)
            ? std::min(cfg.max_cpu_cores, host_cores)
            : host_cores;

    if (limit_cores && preferred_core_offset >= 0 && pool_size > 0) {
        const int start_idx = std::clamp(cfg.cpu_core_start_index, 0, host_cores - 1);
        const int core_id = (start_idx + (preferred_core_offset % pool_size)) % host_cores;
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(core_id, &mask);
        if (::pthread_setaffinity_np(::pthread_self(), sizeof(mask), &mask) != 0) {
            RM_WARN_DETAIL("SystemScheduler", "Failed to pin worker thread to CPU core",
                              thread_name + "@core" + std::to_string(core_id));
        }
    }

    if (high_priority) {
        struct sched_param sp {};
        sp.sched_priority = 20;
        if (::pthread_setschedparam(::pthread_self(), SCHED_RR, &sp) != 0) {
 // 非 root 权限无法设置 SCHED_RR 属于常见情况，发出限频警告并降级为普通线程
            RM_WARN_THROTTLED_DETAIL(
                "SystemScheduler",
                "Real-time thread priority denied by OS permissions",
                10000,
                thread_name + " (run with CAP_SYS_NICE or sudo for SCHED_RR)");
        }
    }
#else
    (void)thread_name;
    (void)high_priority;
    (void)preferred_core_offset;
#endif
}

}  // namespace sched
}  // namespace tools

