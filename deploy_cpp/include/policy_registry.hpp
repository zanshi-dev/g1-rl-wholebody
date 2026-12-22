#pragma once

#include "action_sync.hpp"
#include "deploy_config.hpp"
#include "motion_clip.hpp"
#include "obs_buffer.hpp"
#include "onnx_policy.hpp"

#include <Eigen/Geometry>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace g1::wholebody {

// Joint state and commands are in canonical SDK order.
struct RobotObservation {
  JointVector q{}, qdot{};
  Eigen::Vector3d angular = Eigen::Vector3d::Zero();
  Eigen::Vector3d gravity = Eigen::Vector3d(0, 0, -1);
  Eigen::Quaterniond pelvis = Eigen::Quaterniond::Identity();
  std::array<double, 3> velocity_command{};
};

struct PolicyResult {
  Action raw_action{};
  PositionCommand physical_command{};
};

struct MotorLimits {
  JointVector velocity{}, saturation{};
};

using RawTerms = std::vector<std::vector<float>>;

class PolicySlot {
 public:
  virtual ~PolicySlot() = default;
  const DeployConfig& config() const { return config_; }
  const PositionCommand& nominal() const { return nominal_; }
  const MotorLimits& motors() const { return motors_; }
  double lastInferenceUs() const { return policy_.lastInferenceUs(); }
  void reset();
  std::vector<float> observe(const RobotObservation& state);
  PolicyResult infer(const std::vector<float>& observation);
  PolicyResult infer(const RawTerms& terms);
  ActionSyncResult syncAction(const JointVector& applied_target);
  void setLastAction(const Action& action) { last_action_ = action; }
  std::size_t sdkIndex(std::size_t policy_index) const { return policy_to_sdk_.at(policy_index); }

 protected:
  PolicySlot(DeployConfig config, const std::string& onnx);
  std::vector<float> proprioceptiveTerm(const std::string& name, const RobotObservation& state) const;

 private:
  virtual RawTerms buildTerms(const RobotObservation& state) const = 0;

  DeployConfig config_;
  ObsBuffer history_;
  OnnxPolicy policy_;
  ActionCodec codec_;  // Policy order.
  std::array<std::size_t, kJoints> policy_to_sdk_{};
  PositionCommand nominal_;
  MotorLimits motors_;
  Action last_action_{};
};

class LocoV2Slot final : public PolicySlot {
 public:
  LocoV2Slot(DeployConfig config, const std::string& onnx);

 private:
  RawTerms buildTerms(const RobotObservation& state) const override;
};

struct MotionEntryDiagnostics {
  std::size_t start_frame = 0;
  double joint_max_rad = 0.0, joint_l2_rad = 0.0, qdot_l2_rads = 0.0;
};

class MotionTrackSlot final : public PolicySlot {
 public:
  MotionTrackSlot(DeployConfig config, const std::string& onnx);
  void addClip(const std::string& id, MotionClip clip);
  bool hasClip(const std::string& id) const { return clips_.count(id) != 0; }
  MotionEntryDiagnostics diagnoseEntry(const std::string& id, const JointVector& q,
                                       const JointVector& qdot, std::size_t window) const;
  void begin(const std::string& id, const Eigen::Quaterniond& pelvis, std::size_t start_frame = 0);
  void stop();
  void setFrame(std::size_t frame);
  void advance();
  bool finished() const { return finished_; }
  std::size_t frame() const { return frame_; }

 private:
  RawTerms buildTerms(const RobotObservation& state) const override;
  std::map<std::string, MotionClip> clips_;
  const MotionClip* clip_ = nullptr;
  Eigen::Quaterniond alignment_ = Eigen::Quaterniond::Identity();
  std::size_t frame_ = 0;
  bool playing_ = false, finished_ = false;
};

class PolicyRegistry {
 public:
  void add(const std::string& id, const std::string& onnx, const std::string& yaml);
  void addMotion(const std::string& id, const std::string& onnx, const std::string& yaml);
  bool contains(const std::string& id) const { return policies_.count(id) != 0; }
  std::size_t size() const { return policies_.size(); }
  PolicySlot& slot(const std::string& id) { return *policies_.at(id); }
  const DeployConfig& config(const std::string& id) const { return policies_.at(id)->config(); }
  void reset(const std::string& id) { slot(id).reset(); }
  PolicyResult infer(const std::string& id, const RawTerms& terms) { return slot(id).infer(terms); }
  // At the control tick, inactive slots update their histories without running ONNX.
  std::size_t synchronizeInactive(const std::string& active, const RobotObservation& state,
                                  const JointVector& applied_target);

 private:
  void addPolicy(const std::string& id, const std::string& onnx, DeployConfig config);
  std::map<std::string, std::unique_ptr<PolicySlot>> policies_;
};

}  // namespace g1::wholebody
