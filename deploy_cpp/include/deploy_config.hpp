#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace g1 {
constexpr std::size_t kJoints = 29;
constexpr std::size_t kObservations = 480;
constexpr double kPhysicsDt = 0.002;
using JointArray = std::array<double, kJoints>;
using Action = std::array<float, kJoints>;

struct ClipRange {
  double low;
  double high;
  double apply(double value) const;
};

struct ObservationTerm {
  std::string name;
  std::vector<double> scale;
  std::vector<ClipRange> clip;
  std::size_t history_length = 1;
  std::size_t dimension() const { return scale.size(); }
};

struct DeployConfig {
  double step_dt = 0.0;
  int decimation = 0;
  std::array<int, kJoints> joint_ids_map{};  // policy p -> SDK s
  std::array<std::string, kJoints> joint_names{};  // SDK 顺序，与 Kp/Kd 对齐
  JointArray stiffness{}, damping{}, default_joint_pos{}, action_scale{}, action_offset{};
  std::optional<JointArray> velocity_limit, saturation_effort;  // SDK 序，两项齐全才启用包络
  std::array<ClipRange, kJoints> action_clip{};
  std::optional<double> raw_action_clip;
  std::array<ClipRange, 3> command_ranges{};
  std::vector<ObservationTerm> observations;  // 保留 YAML 中的 term 顺序

  std::string policy_type = "locomotion";
  std::string obs_schema = "loco_v2_term_major_v1";
  double blend_duration_s = 0.24;

  static DeployConfig load(
      const std::string& path,
      bool allow_motion = false);
  static DeployConfig loadMotion(const std::string& path);
  std::size_t observationSize() const;
};

const std::array<std::string, kJoints>& sdkJointNames();
}  // namespace g1
