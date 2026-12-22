#include "deploy_config.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>

namespace g1 {
namespace {
const double inf = std::numeric_limits<double>::infinity();

double finiteNumber(const YAML::Node& node, const std::string& label) {
  const double value = node.as<double>();
  if (!std::isfinite(value)) throw std::runtime_error(label + " must be finite");
  return value;
}

std::vector<double> numbers(const YAML::Node& node, std::size_t size, const std::string& label,
                            bool allow_scalar = false) {
  if (allow_scalar && node.IsScalar()) return std::vector<double>(size, finiteNumber(node, label));
  if (!node.IsSequence() || node.size() != size)
    throw std::runtime_error(label + " must have length " + std::to_string(size));
  std::vector<double> out;
  for (const auto& x : node) out.push_back(finiteNumber(x, label));
  return out;
}

JointArray joints(const YAML::Node& node, const std::string& label, bool allow_scalar = false) {
  const auto v = numbers(node, kJoints, label, allow_scalar);
  JointArray out{};
  std::copy(v.begin(), v.end(), out.begin());
  return out;
}

ClipRange range(const YAML::Node& node, const std::string& label) {
  const auto v = numbers(node, 2, label);
  if (v[0] > v[1]) throw std::runtime_error(label + ": lower bound exceeds upper bound");
  return {v[0], v[1]};
}

std::vector<ClipRange> clips(const YAML::Node& node, std::size_t size, const std::string& label) {
  if (!node || node.IsNull()) return std::vector<ClipRange>(size, {-inf, inf});
  if (node.IsSequence() && node.size() == 2 && node[0].IsScalar())
    return std::vector<ClipRange>(size, range(node, label));
  if (!node.IsSequence() || node.size() != size)
    throw std::runtime_error(label + " must be null, [min,max], or one pair per component");
  std::vector<ClipRange> out;
  for (const auto& x : node) out.push_back(range(x, label));
  return out;
}
}  // namespace

double ClipRange::apply(double value) const { return std::clamp(value, low, high); }

const std::array<std::string, kJoints>& sdkJointNames() {
  static const std::array<std::string, kJoints> names = {
      "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
      "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
      "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
      "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
      "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
      "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
      "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
      "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"};
  return names;
}

DeployConfig DeployConfig::load(
    const std::string& path, bool allow_motion) {
  const auto root = YAML::LoadFile(path);
  DeployConfig c;

  if (root["policy_type"]) {
    c.policy_type = root["policy_type"].as<std::string>();
  }

  const bool motion = c.policy_type == "motion_track";

  if (!motion && c.policy_type != "locomotion")
    throw std::runtime_error("unsupported policy_type");

  if (motion && !allow_motion)
    throw std::runtime_error(
        "motion_track requires multi-policy runtime");

  if (motion && !root["obs_schema"])
    throw std::runtime_error("motion_track requires obs_schema");

  if (root["obs_schema"])
    c.obs_schema = root["obs_schema"].as<std::string>();

  const std::string expected_schema = motion
      ? "motion_track_term_major_v1"
      : "loco_v2_term_major_v1";

  if (c.obs_schema != expected_schema)
    throw std::runtime_error("unsupported obs_schema");

  if (root["blend_duration_s"])
    c.blend_duration_s = finiteNumber(
        root["blend_duration_s"], "blend_duration_s");

  if (std::abs(c.blend_duration_s - 0.24) > 1e-9)
    throw std::runtime_error("blend duration must be 0.24 s");
  c.step_dt = finiteNumber(root["step_dt"], "step_dt");
  if (c.step_dt < kPhysicsDt || c.step_dt > 10.0)
    throw std::runtime_error("step_dt must be between 0.002 and 10 seconds");
  c.decimation = static_cast<int>(std::lround(c.step_dt / kPhysicsDt));
  if (std::abs(c.decimation * kPhysicsDt - c.step_dt) > 1e-8)
    throw std::runtime_error("step_dt must be an integer multiple of 0.002 s");
  const auto ids = root["joint_ids_map"];
  if (!ids.IsSequence() || ids.size() != kJoints) throw std::runtime_error("joint_ids_map must have length 29");
  std::set<int> unique;
  for (std::size_t p = 0; p < kJoints; ++p) {
    const int s = ids[p].as<int>();
    if (s < 0 || s >= static_cast<int>(kJoints) || !unique.insert(s).second)
      throw std::runtime_error("joint_ids_map must be a permutation of 0..28");
    c.joint_ids_map[p] = s;
  }
  c.joint_names = sdkJointNames();
  if (const auto names = root["joint_names"]; names && !names.IsNull()) {
    if (!names.IsSequence() || names.size() != kJoints) throw std::runtime_error("joint_names must have length 29 (SDK order)");
    std::set<std::string> seen;
    for (std::size_t s = 0; s < kJoints; ++s) {
      c.joint_names[s] = names[s].as<std::string>();
      if (c.joint_names[s].empty() || !seen.insert(c.joint_names[s]).second)
        throw std::runtime_error("joint_names must contain 29 distinct names");
    }
  }
  c.stiffness = joints(root["stiffness"], "stiffness");
  c.damping = joints(root["damping"], "damping");
  const auto motorLimits = [&](const char* name) -> std::optional<JointArray> {
    const auto node = root[name];
    if (!node || node.IsNull()) return std::nullopt;
    auto limits = joints(node, name);  // finiteNumber() 拒绝 NaN 和 Inf。
    if (std::any_of(limits.begin(), limits.end(), [](double value) { return value <= 0.0; }))
      throw std::runtime_error(std::string(name) + " entries must be positive (SDK order)");
    return limits;
  };
  c.velocity_limit = motorLimits("velocity_limit");
  c.saturation_effort = motorLimits("saturation_effort");
  if (c.velocity_limit.has_value() != c.saturation_effort.has_value())
    throw std::runtime_error("velocity_limit and saturation_effort must be configured together");
  for (std::size_t s = 0; s < kJoints; ++s)
    if (c.stiffness[s] < 0 || c.damping[s] < 0) throw std::runtime_error("Kp/Kd must be nonnegative");
  c.default_joint_pos = joints(root["default_joint_pos"], "default_joint_pos");
  const auto action = root["actions"]["JointPositionAction"];
  c.action_scale = joints(action["scale"], "actions.JointPositionAction.scale", true);
  c.action_offset = joints(action["offset"], "actions.JointPositionAction.offset", true);
  if (root["action_clip"]) {
    c.raw_action_clip = finiteNumber(root["action_clip"], "action_clip");
    if (*c.raw_action_clip <= 0.0) throw std::runtime_error("action_clip must be positive");
  } else if (motion) {
    c.raw_action_clip = 10.0;
  }
  const auto action_bounds = action["clip"];
  auto limits = std::vector<ClipRange>(kJoints, {-inf, inf});
  if (action_bounds.IsMap()) {
    // Isaac Lab 的动作 clip 字典按关节名正则匹配，限幅对象是处理后的目标位置。
    std::array<bool, kJoints> matched{};
    for (const auto& entry : action_bounds) {
      const std::regex pattern(entry.first.as<std::string>());
      const auto bounds = range(entry.second, "action clip");
      bool any = false;
      for (std::size_t p = 0; p < kJoints; ++p) {
        if (std::regex_match(c.joint_names[c.joint_ids_map[p]], pattern)) {
          if (matched[p]) throw std::runtime_error("action clip patterns overlap");
          limits[p] = bounds;
          matched[p] = true;
          any = true;
        }
      }
      if (!any) throw std::runtime_error("action clip pattern matches no joints");
    }
  } else {
    limits = clips(action_bounds, kJoints, "action clip");
  }
  std::copy(limits.begin(), limits.end(), c.action_clip.begin());

  c.command_ranges.fill({-inf, inf});
  const auto commands = root["commands"];
  if (commands && commands["base_velocity"] && commands["base_velocity"]["ranges"]) {
    const auto ranges = commands["base_velocity"]["ranges"];
    const std::array<std::string, 3> keys = {"lin_vel_x", "lin_vel_y", "ang_vel_z"};
    for (std::size_t i = 0; i < keys.size(); ++i)
      if (ranges[keys[i]] && !ranges[keys[i]].IsNull()) c.command_ranges[i] = range(ranges[keys[i]], keys[i]);
  }

  if (motion) {
    if (!root["joint_names"])
      throw std::runtime_error(
          "motion_track requires explicit SDK joint names");

    const auto action_names = action["joint_names"];

    if (!action_names.IsSequence() ||
        action_names.size() != kJoints)
      throw std::runtime_error(
          "motion_track requires action joint names");

    for (std::size_t p = 0; p < kJoints; ++p) {
      if (action_names[p].as<std::string>() !=
          c.joint_names[c.joint_ids_map[p]])
        throw std::runtime_error("action joint order mismatch");
    }
  }

  std::map<std::string, std::size_t> dimensions = {
      {"base_ang_vel", 3},
      {"projected_gravity", 3},
      {"joint_pos_rel", 29},
      {"joint_vel_rel", 29},
      {"last_action", 29}
  };

  if (motion) {
    dimensions["q_ref_preview"] = 87;
    dimensions["qdot_ref_preview"] = 87;
    dimensions["anchor_orientation_6d"] = 6;
  } else {
    dimensions["velocity_commands"] = 3;
  }

  const auto observations = root["observations"];

  if (!observations.IsMap() ||
      observations.size() != dimensions.size())
    throw std::runtime_error(
        "actor observation schema term count mismatch");

  const std::array<std::string, 8> motion_term_order = {
      "base_ang_vel",
      "projected_gravity",
      "joint_pos_rel",
      "joint_vel_rel",
      "last_action",
      "q_ref_preview",
      "qdot_ref_preview",
      "anchor_orientation_6d"
  };

  std::set<std::string> terms;
  for (const auto& entry : observations) {
    ObservationTerm term;
    term.name = entry.first.as<std::string>();

    if (motion &&
        term.name != motion_term_order.at(c.observations.size()))
      throw std::runtime_error(
          "motion_track observation term order mismatch");
    const auto dim = dimensions.find(term.name);
    if (dim == dimensions.end() || !terms.insert(term.name).second)
      throw std::runtime_error("unknown or duplicate observation term: " + term.name);
    term.scale = numbers(entry.second["scale"], dim->second, term.name + ".scale", true);
    term.clip = clips(entry.second["clip"], dim->second, term.name + ".clip");
    const int history = entry.second["history_length"].as<int>();
    if (history < 1 || history > static_cast<int>(kObservations))
      throw std::runtime_error(term.name + ".history_length must be in 1..480");
    if (motion && history != 1)
      throw std::runtime_error(
          "motion_track v1 requires history_length=1");

    term.history_length = static_cast<std::size_t>(history);
    c.observations.push_back(std::move(term));
  }
  const std::size_t expected_size =
      motion ? 273 : kObservations;

  if (c.observationSize() != expected_size)
    throw std::runtime_error("observation size mismatch");

  if (motion && c.decimation != 10)
    throw std::runtime_error(
        "motion_track requires 50 Hz control");
  return c;
}

DeployConfig DeployConfig::loadMotion(const std::string& path) {
  auto config = load(path, true);
  if (config.policy_type == "motion_track") return config;

  // The Python evaluator also accepts the BaselineV2 YAML as a motor template.
  // Its locomotion observations are replaced by the tracking actor's training scales.
  config.policy_type = "motion_track";
  config.obs_schema = "motion_track_term_major_v1";
  config.raw_action_clip = config.raw_action_clip.value_or(10.0);
  config.observations.clear();
  const auto add = [&](const char* name, std::size_t dim, double scale = 1.0) {
    config.observations.push_back({name, std::vector<double>(dim, scale),
                                   std::vector<ClipRange>(dim, {-inf, inf}), 1});
  };
  add("base_ang_vel", 3, 0.2f);
  add("projected_gravity", 3);
  add("joint_pos_rel", 29);
  add("joint_vel_rel", 29, 0.05f);
  add("last_action", 29);
  add("q_ref_preview", 87);
  add("qdot_ref_preview", 87, 0.05f);
  add("anchor_orientation_6d", 6);
  return config;
}

std::size_t DeployConfig::observationSize() const {
  std::size_t size = 0;
  for (const auto& term : observations) size += term.dimension() * term.history_length;
  return size;
}
}  // namespace g1
