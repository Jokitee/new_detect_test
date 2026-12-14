/*
================================================================================
 文件名：rm_vision_main.cpp
 功 能：RM_Vision_Think 统一零参数主入口
 说 明
 1. 彻底摒弃冗长命令行传参：启动时自动读取 `config/camera_config.yaml` 与
 `config/runtime_config.yaml`，并遵循 `config/build_config.lua` 编译期开关。
 2. 自动根据 RM_CFG_ENABLE_VEHICLE_OBSERVER 切换两条节点流水线
 - 0
 CameraNode -> DetectorNode -> PoseNode -> ControlNode -> VisualizerNode
 - 1
 CameraNode -> ObserverNode -> ControlNode -> VisualizerNode
 3. 当 enable_thread_opt = 1 时，CameraNode 运行在独立异步采集线程并通过
 LatestTopicChannel<ImageFrameMsg> 无积压投递最新帧。
================================================================================
*/

#include "rm_ros/camera_node.hpp"
#include "rm_ros/control_node.hpp"
#include "rm_ros/detector_node.hpp"
#include "rm_ros/messages.hpp"
#include "rm_ros/pose_node.hpp"
#include "rm_ros/ros2_adapter.hpp"
#include "rm_ros/visualizer_node.hpp"
#include "tools/config.hpp"
#include "tools/node.hpp"
#include "tools/sched.hpp"
#include "tools/log.hpp"

#if RM_CFG_ENABLE_VEHICLE_OBSERVER
#include "rm_ros/observer_node.hpp"
#endif

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::filesystem::create_directories("logs");

 // 1. 加载 SRP 分离的摄像头配置与运行时配置
    tools::cfg::CameraConfig cam_cfg;
    tools::cfg::RuntimeConfig rt_cfg;
    tools::cfg::Loader::load_camera_config("config/camera_config.yaml", cam_cfg);
    tools::cfg::Loader::load_runtime_config("config/runtime_config.yaml", rt_cfg);

 // 若编译期明确指定默认观测器，且 runtime 配置一致时保持清晰启动日志
#if RM_CFG_ENABLE_VEHICLE_OBSERVER
    const char* mode_tag = "VEHICLE_OBSERVER";
#else
    const char* mode_tag = "TRADITIONAL_NO_OBSERVER";
#endif

 // 2. 应用系统调度优化策略
    const tools::sched::Status sched_st =
        tools::sched::Manager::apply_process_policy(rt_cfg.scheduler);

    std::cout << "=================================================================\n"
              << "[RM_Vision] Mode       : " << mode_tag << "\n"
              << "[RM_Vision] Scheduler  : " << sched_st.summary << "\n"
              << "[RM_Vision] CameraCfg  : exposure=" << cam_cfg.exposure_us
              << "us, size=" << cam_cfg.cam_width << "x" << cam_cfg.cam_height
              << ", downsample=" << cam_cfg.enable_downsample
              << ", undistort=" << cam_cfg.enable_undistort << "\n"
              << "=================================================================\n";

 // 3. 初始化可选 ROS2 桥接
    rm::ros::Ros2Bridge ros2_bridge;
    ros2_bridge.init(argc, argv, "rm_vision_node");

 // 4. 按 SRP 依次初始化各功能节点
    rm::ros::CameraNode camera_node(cam_cfg);
    if (!camera_node.init()) {
        RM_ERR("Pipeline", "CameraNode initialization failed; aborting startup");
        ros2_bridge.shutdown();
        return 1;
    }

    rm::ros::ControlNode control_node(cam_cfg, rt_cfg);
    control_node.init();

    rm::ros::VisualizerNode vis_node(rt_cfg, camera_node.stream_fps());
    vis_node.init();

#if RM_CFG_ENABLE_VEHICLE_OBSERVER
    rm::ros::ObserverNode observer_node(cam_cfg, rt_cfg);
    if (!observer_node.init()) {
        RM_ERR("Pipeline", "ObserverNode initialization failed; aborting startup");
        vis_node.shutdown();
        control_node.shutdown();
        camera_node.shutdown();
        ros2_bridge.shutdown();
        return 1;
    }
    std::cout << "[RM_Vision] Observer   : "
              << (rt_cfg.use_g5_imm_ukf ? "G5_IMM_UKF" : "SP25_CV_EKF")
              << " | Planner=" << rt_cfg.enable_tinympc_planner << "\n";
#else
    rm::ros::PoseNode pose_node(rt_cfg);
    if (!pose_node.init()) {
        RM_ERR("Pipeline", "PoseNode initialization failed; aborting startup");
        vis_node.shutdown();
        control_node.shutdown();
        camera_node.shutdown();
        ros2_bridge.shutdown();
        return 1;
    }

    rm::ros::DetectorNode detector_node(rt_cfg, pose_node.template_class_names());
    if (!detector_node.init()) {
        RM_ERR("Pipeline", "DetectorNode initialization failed; aborting startup");
        pose_node.shutdown();
        vis_node.shutdown();
        control_node.shutdown();
        camera_node.shutdown();
        ros2_bridge.shutdown();
        return 1;
    }
    std::cout << "[RM_Vision] Detector   : " << detector_node.backend_summary()
              << " | CornerPrior=" << pose_node.corner_backend_summary() << "\n";
#endif

 // 5. 根据 enable_thread_opt 决定「异步采集流水线」或「同步单线程循环」
    const bool use_async_cam =
        (rt_cfg.scheduler.enable_thread_opt != 0) && (cam_cfg.input_mode == 0);
    tools::node::LatestChannel<rm::ros::ImageFrameMsg> img_channel("/rm_vision/image_frame");
    std::thread cam_thread;

    if (use_async_cam) {
        cam_thread = std::thread([&]() {
            tools::sched::Manager::configure_worker_thread(
                "CameraNode", true, 0, rt_cfg.scheduler);
            while (!g_stop_requested.load(std::memory_order_relaxed)) {
                rm::ros::ImageFrameMsg msg;
                if (camera_node.grab_frame(msg)) {
                    img_channel.publish(std::move(msg));
                } else if (msg.eof) {
                    g_stop_requested.store(true, std::memory_order_relaxed);
                    break;
                }
            }
            img_channel.close();
        });
    }

 // 6. 主节点编排循环
    uint64_t processed_frames = 0;
    while (!g_stop_requested.load(std::memory_order_relaxed) && ros2_bridge.ok()) {
        if (rt_cfg.output_max_frames > 0 &&
            static_cast<int>(processed_frames) >= rt_cfg.output_max_frames) {
            break;
        }

        rm::ros::ImageFrameMsg frame;
        if (use_async_cam) {
            if (!img_channel.wait_take(frame, 100)) {
                continue;
            }
        } else {
            if (!camera_node.grab_frame(frame)) {
                if (frame.eof) break;
                continue;
            }
        }

        ++processed_frames;
        const auto loop_t0 = std::chrono::steady_clock::now();
        const tav_pose::GimbalFeedback fb_latest = control_node.latest_feedback();
        const tav_pose::GimbalFeedback fb_img = control_node.feedback_at(frame.exposure_mid_stamp);

        rm::ros::AimCommandMsg aim_cmd;
        bool keep_running = true;

#if RM_CFG_ENABLE_VEHICLE_OBSERVER
        rm::ros::ObserverStepResult obs_res =
            observer_node.process(frame, fb_latest, fb_img, vis_node.needs_canvas());
        aim_cmd = obs_res.aim_cmd;
        control_node.dispatch_command(aim_cmd);
        ros2_bridge.publish_aim(aim_cmd);

        const tav_pose::SerialTxStatus txs = control_node.latest_tx_status();
        if (processed_frames % 30 == 0) {
            std::printf(
                "[f=%llu] obs=%s trk=%s det=%.1fms m1=%.1fms loop=%.1fms acc=%d rej=%d nis=%.2f | TX=%s(%+.2f,%+.2f)\n",
                static_cast<unsigned long long>(frame.seq),
                aim_cmd.observer_tag.c_str(), aim_cmd.tracker_state.c_str(),
                obs_res.det_stats.det_ms, obs_res.det_stats.m1_ms, obs_res.loop_ms,
                obs_res.det_stats.m1_accepted_count, obs_res.det_stats.m1_rejected_count,
                aim_cmd.nis,
                aim_cmd.valid ? "ON" : "NO", aim_cmd.delta_yaw_deg, aim_cmd.delta_pitch_deg);
        }
        keep_running = vis_node.render_observer_canvas(
            obs_res.debug_canvas, aim_cmd, fb_latest, txs, control_node.serial_open());
#else
        const rm::ros::DetectionArrayMsg dets = detector_node.process(frame);
        const rm::ros::PoseArrayMsg poses = pose_node.process(frame, dets);
        aim_cmd = control_node.compute_direct_aim(poses);
        control_node.dispatch_command(aim_cmd);
        ros2_bridge.publish_aim(aim_cmd);

        const double loop_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - loop_t0).count();
        const tav_pose::SerialTxStatus txs = control_node.latest_tx_status();
        if (processed_frames % 30 == 0) {
            std::printf(
                "[f=%llu] TRADITIONAL det=%.1fms pose=%.1fms loop=%.1fms raw=%zu acc=%d rej=%d | TX=%s(%+.2f,%+.2f)\n",
                static_cast<unsigned long long>(frame.seq),
                dets.det_ms, poses.solve_ms, loop_ms,
                dets.detections.size(), poses.accepted_count, poses.rejected_count,
                aim_cmd.valid ? "ON" : "NO", aim_cmd.delta_yaw_deg, aim_cmd.delta_pitch_deg);
        }
        keep_running = vis_node.render_traditional(
            frame, poses, aim_cmd, fb_latest, txs, control_node.serial_open(),
            loop_ms, pose_node.templates());
#endif

        if (!keep_running) {
            g_stop_requested.store(true, std::memory_order_relaxed);
            break;
        }
    }

 // 7. 逆序优雅关闭全部节点
    g_stop_requested.store(true, std::memory_order_relaxed);
    img_channel.close();
    if (cam_thread.joinable()) {
        cam_thread.join();
    }
#if RM_CFG_ENABLE_VEHICLE_OBSERVER
    observer_node.shutdown();
#else
    detector_node.shutdown();
    pose_node.shutdown();
#endif
    vis_node.shutdown();
    control_node.shutdown();
    camera_node.shutdown();
    ros2_bridge.shutdown();

    RM_INFO("Pipeline",
            "Shutdown cleanly | warnings=" + std::to_string(tools::log::total_warnings()) +
                " errors=" + std::to_string(tools::log::total_errors()));
    return 0;
}

