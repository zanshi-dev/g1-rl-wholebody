cmake_minimum_required(VERSION 3.18)
project(g1_sim2sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(MUJOCO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mujoco" CACHE PATH "MuJoCo distribution")
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime distribution")
find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h PATHS "${MUJOCO_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(MUJOCO_LIBRARY mujoco PATHS "${MUJOCO_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATHS "${ONNXRUNTIME_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(glfw3 3.3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_library(g1_policy src/onnx_policy.cpp)
target_include_directories(g1_policy PUBLIC include)
target_include_directories(g1_policy SYSTEM PUBLIC "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(g1_policy PUBLIC "${ONNXRUNTIME_LIBRARY}")

add_library(g1_sim src/deploy_config.cpp src/mujoco_sim.cpp src/recording.cpp)
target_include_directories(g1_sim PUBLIC include)
target_include_directories(g1_sim SYSTEM PUBLIC "${MUJOCO_INCLUDE_DIR}")
target_link_libraries(g1_sim PUBLIC g1_policy "${MUJOCO_LIBRARY}" yaml-cpp Eigen3::Eigen glfw OpenGL::GL)

add_library(g1_wbc src/motion_clip.cpp src/policy_registry.cpp src/wbc_fsm.cpp)
target_link_libraries(g1_wbc PUBLIC g1_sim OpenSSL::Crypto)
add_executable(g1_wbc_sim src/wbc_main.cpp)
target_link_libraries(g1_wbc_sim PRIVATE g1_wbc)
add_executable(g1_motion_parity src/motion_parity.cpp)
target_link_libraries(g1_motion_parity PRIVATE g1_wbc)

add_executable(g1_sim2sim src/main.cpp)
target_link_libraries(g1_sim2sim PRIVATE g1_sim)
add_executable(test_onnx_parity tests/test_onnx_parity.cpp)
target_link_libraries(test_onnx_parity PRIVATE g1_policy)

foreach(target g1_policy g1_sim g1_wbc g1_sim2sim g1_wbc_sim g1_motion_parity test_onnx_parity)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(${target} PROPERTIES
    BUILD_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib")
endforeach()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_sim_contracts tests/test_sim_contracts.cpp)
  target_link_libraries(test_sim_contracts PRIVATE g1_sim)
  target_compile_options(test_sim_contracts PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_sim_contracts PROPERTIES BUILD_RPATH "${MUJOCO_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib")
  add_test(NAME sim_contracts COMMAND test_sim_contracts "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()

# Whole-body multi-policy mathematical contracts.
if(BUILD_TESTING)
  add_executable(
    test_policy_blender
    tests/test_policy_blender.cpp
  )

  target_include_directories(
    test_policy_blender PRIVATE include
  )

  target_compile_options(
    test_policy_blender PRIVATE
    -Wall -Wextra -Wpedantic
  )

  add_test(
    NAME policy_blender
    COMMAND test_policy_blender
  )
endif()

if(BUILD_TESTING)
  add_executable(
    test_policy_registry
    tests/test_policy_registry.cpp
  )

  target_link_libraries(
    test_policy_registry PRIVATE g1_wbc
  )

  target_compile_options(
    test_policy_registry PRIVATE
    -Wall -Wextra -Wpedantic
  )

  add_test(
    NAME policy_registry
    COMMAND test_policy_registry
      "${CMAKE_CURRENT_SOURCE_DIR}/.."
  )

  add_executable(test_wbc_runtime tests/test_wbc_runtime.cpp)
  target_link_libraries(test_wbc_runtime PRIVATE g1_wbc)
  target_compile_options(test_wbc_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME wbc_runtime COMMAND test_wbc_runtime "${CMAKE_CURRENT_SOURCE_DIR}/..")
  add_test(NAME wbc_entry_gate COMMAND test_wbc_runtime "${CMAKE_CURRENT_SOURCE_DIR}/.."
    --gate $<TARGET_FILE:g1_wbc_sim>)
endif()
