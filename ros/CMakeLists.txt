# ==============================================================================
#   文件名：ros/CMakeLists.txt
#   功  能：ROS2 colcon 构建入口，复用统一节点与扁平化模块源码
# ==============================================================================
cmake_minimum_required(VERSION 3.16)
project(rm_vision_nodes)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# 1开启，0关闭
set(RM_ENABLE_VEHICLE_OBSERVER 1 CACHE STRING "1=Observer, 0=Traditional")
set(RM_ENABLE_G5_IMM_UKF       1 CACHE STRING "1=Compile G5 IMM-UKF, 0=EKF only")
set(RM_ENABLE_TINYMPC_PLANNER  0 CACHE STRING "1=Compile TinyMPC, 0=Off")
set(RM_ENABLE_UDP_PLOTTER      0 CACHE STRING "1=Compile Plotter, 0=Off")
set(RM_ENABLE_MVSDK            1 CACHE STRING "1=Enable MVSDK, 0=Offline")

get_filename_component(CPP_DEPLOY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(OpenCV REQUIRED)

file(GLOB CORE_TOP_SRCS "${CPP_DEPLOY_ROOT}/src/*.cpp")
file(GLOB POSE_SRCS "${CPP_DEPLOY_ROOT}/src/pose/*.cpp")

set(CORE_SRCS
  "${CPP_DEPLOY_ROOT}/tools/src/log.cpp"
  "${CPP_DEPLOY_ROOT}/tools/src/sched.cpp"
  "${CPP_DEPLOY_ROOT}/tools/src/yaml_parser.cpp"
  "${CPP_DEPLOY_ROOT}/tools/src/camera_config.cpp"
  "${CPP_DEPLOY_ROOT}/tools/src/runtime_config.cpp"
  ${CORE_TOP_SRCS}
  ${POSE_SRCS}
  "${CMAKE_CURRENT_SOURCE_DIR}/src/camera_node.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/detector_node.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/pose_node.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/control_node.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/visualizer_node.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/rm_vision_main.cpp"
)

if(RM_ENABLE_VEHICLE_OBSERVER EQUAL 1)
  find_package(Eigen3 REQUIRED)
  find_package(yaml-cpp REQUIRED)
  find_package(fmt REQUIRED)
  file(GLOB EKF_SRCS "${CPP_DEPLOY_ROOT}/observer/ekf/*.cpp")
  file(GLOB TRK_SRCS "${CPP_DEPLOY_ROOT}/observer/tracker/*.cpp")
  file(GLOB AIM_SRCS "${CPP_DEPLOY_ROOT}/observer/aim/*.cpp")
  list(APPEND CORE_SRCS
    "${CPP_DEPLOY_ROOT}/tools/src/math_tools.cpp"
    "${CPP_DEPLOY_ROOT}/tools/src/trajectory.cpp"
    "${CPP_DEPLOY_ROOT}/tools/src/img_tools.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/observer_node.cpp"
    ${EKF_SRCS}
    ${TRK_SRCS}
    ${AIM_SRCS}
  )
  if(RM_ENABLE_G5_IMM_UKF EQUAL 1)
    list(APPEND CORE_SRCS
      "${CPP_DEPLOY_ROOT}/observer/imm/imm_ukf_math.cpp"
      "${CPP_DEPLOY_ROOT}/observer/imm/imm_ukf_mix.cpp"
      "${CPP_DEPLOY_ROOT}/observer/imm/imm_ukf_update.cpp"
    )
  endif()
  if(RM_ENABLE_TINYMPC_PLANNER EQUAL 1)
    file(GLOB TINYMPC_SRCS "${CPP_DEPLOY_ROOT}/observer/planner/tinympc/*.cpp")
    list(APPEND CORE_SRCS
      "${CPP_DEPLOY_ROOT}/observer/planner/planner.cpp"
      ${TINYMPC_SRCS}
    )
  endif()
  if(RM_ENABLE_UDP_PLOTTER EQUAL 1)
    list(APPEND CORE_SRCS "${CPP_DEPLOY_ROOT}/tools/src/plotter.cpp")
  endif()
endif()

add_executable(rm_vision_node ${CORE_SRCS})

target_include_directories(rm_vision_node PRIVATE
  "${CPP_DEPLOY_ROOT}/include"
  "${CPP_DEPLOY_ROOT}/tools/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CPP_DEPLOY_ROOT}/observer/include"
  "${CPP_DEPLOY_ROOT}/observer/ekf"
  "${CPP_DEPLOY_ROOT}/observer/planner"
)

target_compile_definitions(rm_vision_node PRIVATE
  RM_CFG_ENABLE_ROS2_BRIDGE=1
  RM_CFG_ENABLE_VEHICLE_OBSERVER=${RM_ENABLE_VEHICLE_OBSERVER}
  RM_CFG_ENABLE_G5_IMM_UKF=${RM_ENABLE_G5_IMM_UKF}
  RM_CFG_ENABLE_TINYMPC_PLANNER=${RM_ENABLE_TINYMPC_PLANNER}
  RM_CFG_ENABLE_UDP_PLOTTER=${RM_ENABLE_UDP_PLOTTER}
  TAV_WITH_MVSDK=${RM_ENABLE_MVSDK}
  RM_DEPLOY_ROOT_DIR="${CPP_DEPLOY_ROOT}"
  SP_AIM_SOURCE_DIR="${CPP_DEPLOY_ROOT}/observer"
  NEW_DETECT_ROOT_DIR="${CPP_DEPLOY_ROOT}"
)

ament_target_dependencies(rm_vision_node rclcpp geometry_msgs OpenCV)
if(RM_ENABLE_VEHICLE_OBSERVER EQUAL 1)
  target_link_libraries(rm_vision_node Eigen3::Eigen yaml-cpp fmt::fmt)
endif()
if(RM_ENABLE_MVSDK EQUAL 1)
  target_link_libraries(rm_vision_node MVSDK)
endif()

install(TARGETS rm_vision_node DESTINATION lib/${PROJECT_NAME})
ament_package()
