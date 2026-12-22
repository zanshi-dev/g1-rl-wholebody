#include "policy_registry.hpp"

#include <limits>
#include <utility>

namespace g1::wholebody {
namespace {
constexpr std::array<int, kJoints> kG1mPolicyToSdk = {
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
};

std::size_t canonicalIndex(const std::string& name) {
  const auto& canonical = sdkJointNames();
  const auto found = std::find(canonical.begin(), canonical.end(), name);
  if (found == canonical.end()) throw std::invalid_argument("unknown SDK joint: " + name);
  return static_cast<std::size_t>(found - canonical.begin());
}

Eigen::Quaterniond yaw(const Eigen::Quaterniond& value) {
  const auto q = value.normalized();
  const double angle = std::atan2(2.0 * (q.w() * q.z() + q.x() * q.y()),
                                 1.0 - 2.0 * (q.y() * q.y() + q.z() * q.z()));
  return Eigen::Quaterniond(Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()));
}

Eigen::Quaterniond quaternion(const MotionClip::Quaternion& q) {
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized();
}
}  // namespace

PolicySlot::PolicySlot(DeployConfig config, const std::string& onnx)
    : config_(std::move(config)), history_(config_.observations), policy_(onnx, config_.observationSize()) {
  if (config_.decimation != kDecimation) throw std::invalid_argument("policy slots require 50 Hz");
  const double raw_limit = config_.raw_action_clip.value_or(std::numeric_limits<double>::infinity());
  for (std::size_t p = 0; p < kJoints; ++p) {
    const auto s = config_.joint_ids_map[p];
    const auto j = policy_to_sdk_[p] = canonicalIndex(config_.joint_names[s]);
    const double offset = config_.action_offset[p], scale = config_.action_scale[p];
    if (scale <= 1e-12) throw std::invalid_argument("action scale must be positive");
    codec_.offset[p] = offset;
    codec_.scale[p] = scale;
    codec_.lower[p] = std::max(-raw_limit, (config_.action_clip[p].low - offset) / scale);
    codec_.upper[p] = std::min(raw_limit, (config_.action_clip[p].high - offset) / scale);
    nominal_.target[j] = config_.default_joint_pos[p];
    nominal_.kp[j] = config_.stiffness[s];
    nominal_.kd[j] = config_.damping[s];
    if (config_.velocity_limit) {
      motors_.velocity[j] = (*config_.velocity_limit)[s];
      motors_.saturation[j] = (*config_.saturation_effort)[s];
    }
  }
  syncAction(nominal_.target);  // Validate effective raw and target bounds at startup.
  reset();
}

void PolicySlot::reset() {
  last_action_.fill(0.0f);
  history_.reset();
}

std::vector<float> PolicySlot::observe(const RobotObservation& state) {
  return history_.push(buildTerms(state));
}

PolicyResult PolicySlot::infer(const RawTerms& terms) {
  return infer(history_.push(terms));
}

PolicyResult PolicySlot::infer(const std::vector<float>& observation) {
  PolicyResult result{policy_.infer(observation), nominal_};
  const double raw_limit = config_.raw_action_clip.value_or(std::numeric_limits<double>::infinity());
  for (std::size_t p = 0; p < kJoints; ++p) {
    last_action_[p] = static_cast<float>(std::clamp(double(result.raw_action[p]), -raw_limit, raw_limit));
    const double target = codec_.offset[p] + codec_.scale[p] * last_action_[p];
    result.physical_command.target[policy_to_sdk_[p]] = config_.action_clip[p].apply(target);
  }
  validate_command(result.physical_command);
  return result;
}

ActionSyncResult PolicySlot::syncAction(const JointVector& applied_target) {
  JointVector target{};
  for (std::size_t p = 0; p < kJoints; ++p) target[p] = applied_target[policy_to_sdk_[p]];
  const auto result = reconstruct_last_action(target, codec_);
  std::copy(result.clipped.begin(), result.clipped.end(), last_action_.begin());
  return result;
}

std::vector<float> PolicySlot::proprioceptiveTerm(const std::string& name, const RobotObservation& state) const {
  if (name == "base_ang_vel") return {float(state.angular.x()), float(state.angular.y()), float(state.angular.z())};
  if (name == "projected_gravity") return {float(state.gravity.x()), float(state.gravity.y()), float(state.gravity.z())};
  if (name == "last_action") return {last_action_.begin(), last_action_.end()};
  if (name == "velocity_commands") return {state.velocity_command.begin(), state.velocity_command.end()};
  if (name != "joint_pos_rel" && name != "joint_vel_rel") throw std::logic_error("unknown proprioceptive term");
  std::vector<float> result(kJoints);
  for (std::size_t p = 0; p < kJoints; ++p) {
    const auto j = policy_to_sdk_[p];
    if (name == "joint_vel_rel") result[p] = float(state.qdot[j]);
    else if (config_.policy_type == "motion_track")
      result[p] = float(state.q[j]) - float(config_.default_joint_pos[p]);
    else result[p] = float(state.q[j] - config_.default_joint_pos[p]);
  }
  return result;
}

LocoV2Slot::LocoV2Slot(DeployConfig config, const std::string& onnx)
    : PolicySlot(std::move(config), onnx) {
  constexpr std::array<const char*, 6> order = {
      "base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel", "joint_vel_rel", "last_action",
  };
  if (this->config().policy_type != "locomotion" || this->config().observations.size() != order.size())
    throw std::invalid_argument("LOCO_V2 requires the BaselineV2 schema");
  for (std::size_t i = 0; i < order.size(); ++i) {
    const auto& term = this->config().observations[i];
    if (term.name != order[i] || term.history_length != 5)
      throw std::invalid_argument("LOCO_V2 requires ordered term-major five-frame history");
  }
}

RawTerms LocoV2Slot::buildTerms(const RobotObservation& state) const {
  RawTerms terms;
  for (const auto& term : config().observations) terms.push_back(proprioceptiveTerm(term.name, state));
  return terms;
}

MotionTrackSlot::MotionTrackSlot(DeployConfig config, const std::string& onnx)
    : PolicySlot(std::move(config), onnx) {
  if (this->config().policy_type != "motion_track")
    throw std::invalid_argument("MOTION_TRACK requires the motion_track schema");
  for (std::size_t p = 0; p < kJoints; ++p)
    if (sdkIndex(p) != std::size_t(kG1mPolicyToSdk[p]))
      throw std::invalid_argument("MOTION_TRACK joint order must match G1M POLICY_JOINT_NAMES");
}

void MotionTrackSlot::addClip(const std::string& id, MotionClip clip) {
  if (id.empty() || clip.frames() < 2 || hasClip(id)) throw std::invalid_argument("invalid or duplicate motion clip: " + id);
  const auto inserted = clips_.emplace(id, std::move(clip));
  if (!clip_) clip_ = &inserted.first->second;
}

MotionEntryDiagnostics MotionTrackSlot::diagnoseEntry(const std::string& id, const JointVector& q,
                                                       const JointVector& qdot, std::size_t window) const {
  const auto& clip = clips_.at(id);
  const auto last = std::min(window, clip.frames() - 1);
  MotionEntryDiagnostics best;
  double best_cost = std::numeric_limits<double>::infinity();
  for (std::size_t frame = 0; frame <= last; ++frame) {
    double joint_max = 0.0, joint_sq = 0.0, velocity_sq = 0.0;
    for (std::size_t p = 0; p < kJoints; ++p) {
      const auto sdk = sdkIndex(p);
      const double joint_error = q[sdk] - clip.jointPos(frame)[p];
      const double velocity_error = qdot[sdk] - clip.jointVel(frame)[p];
      joint_max = std::max(joint_max, std::abs(joint_error));
      joint_sq += joint_error * joint_error;
      velocity_sq += velocity_error * velocity_error;
    }
    const double cost = joint_sq + 0.05 * velocity_sq;
    if (cost < best_cost) {
      best_cost = cost;
      best = {frame, joint_max, std::sqrt(joint_sq), std::sqrt(velocity_sq)};
    }
  }
  if (!std::isfinite(best_cost)) throw std::invalid_argument("nonfinite motion entry cost");
  return best;
}

void MotionTrackSlot::begin(const std::string& id, const Eigen::Quaterniond& pelvis, std::size_t start_frame) {
  const auto& clip = clips_.at(id);
  if (start_frame >= clip.frames()) throw std::out_of_range("motion start frame");
  clip_ = &clip;
  alignment_ = yaw(pelvis) * yaw(quaternion(clip.anchorQuat(start_frame))).conjugate();
  frame_ = start_frame;
  finished_ = frame_ + 1 == clip.frames();
  playing_ = true;
}

void MotionTrackSlot::stop() {
  frame_ = 0;
  playing_ = false;
  finished_ = false;
}

void MotionTrackSlot::setFrame(std::size_t frame) {
  if (!clip_ || frame >= clip_->frames()) throw std::out_of_range("motion frame");
  frame_ = frame;
}

void MotionTrackSlot::advance() {
  if (!playing_) return;
  if (frame_ + 1 < clip_->frames()) ++frame_;
  finished_ = frame_ + 1 == clip_->frames();
}

RawTerms MotionTrackSlot::buildTerms(const RobotObservation& state) const {
  if (!clip_) throw std::logic_error("MOTION_TRACK requires a preloaded motion clip");
  RawTerms terms;
  for (const auto& term : config().observations) {
    if (term.name == "q_ref_preview" || term.name == "qdot_ref_preview") {
      auto& preview = terms.emplace_back();
      preview.reserve(3 * kJoints);
      for (std::size_t offset = 0; offset < 3; ++offset) {
        const auto i = std::min(frame_ + offset, clip_->frames() - 1);
        const auto& sample = term.name == "q_ref_preview" ? clip_->jointPos(i) : clip_->jointVel(i);
        preview.insert(preview.end(), sample.begin(), sample.end());
      }
    } else if (term.name == "anchor_orientation_6d") {
      const auto ref = quaternion(clip_->anchorQuat(frame_));
      const auto align = playing_ ? alignment_ : yaw(state.pelvis) * yaw(ref).conjugate();
      const auto matrix = (state.pelvis.normalized().conjugate() * align * ref).normalized().toRotationMatrix();
      terms.push_back({float(matrix(0, 0)), float(matrix(1, 0)), float(matrix(2, 0)),
                       float(matrix(0, 1)), float(matrix(1, 1)), float(matrix(2, 1))});
    } else {
      terms.push_back(proprioceptiveTerm(term.name, state));
    }
  }
  return terms;
}

void PolicyRegistry::add(const std::string& id, const std::string& onnx, const std::string& yaml) {
  addPolicy(id, onnx, DeployConfig::load(yaml, true));
}

void PolicyRegistry::addMotion(const std::string& id, const std::string& onnx, const std::string& yaml) {
  addPolicy(id, onnx, DeployConfig::loadMotion(yaml));
}

void PolicyRegistry::addPolicy(const std::string& id, const std::string& onnx, DeployConfig config) {
  if (id.empty() || contains(id)) throw std::invalid_argument("empty or duplicate policy id");
  std::unique_ptr<PolicySlot> entry;
  if (config.policy_type == "motion_track") entry = std::make_unique<MotionTrackSlot>(std::move(config), onnx);
  else entry = std::make_unique<LocoV2Slot>(std::move(config), onnx);
  policies_.emplace(id, std::move(entry));
}

std::size_t PolicyRegistry::synchronizeInactive(const std::string& active, const RobotObservation& state,
                                                const JointVector& applied_target) {
  std::size_t clipped = 0;
  for (auto& [id, policy] : policies_) {
    if (id == active) continue;
    clipped += policy->syncAction(applied_target).clipped_joints;
    auto input = state;
    input.velocity_command = {};
    policy->observe(input);
  }
  return clipped;
}

}  // namespace g1::wholebody
