#include "wbc_fsm.hpp"

namespace g1::wholebody {

const char* stateName(WbcState state) {
  switch (state) {
    case WbcState::LOCO_V2: return "LOCO_V2";
    case WbcState::MOTION_TRACK: return "MOTION_TRACK";
    case WbcState::E_STOP: return "E_STOP";
    case WbcState::DAMPING_SETTLE: return "DAMPING_SETTLE";
    case WbcState::FALL_RECOVERY: return "FALL_RECOVERY";
  }
  return "UNKNOWN";
}

void WbcFsm::transition(WbcState state, const PositionCommand& applied) {
  validate_command(applied);
  source_ = applied;
  blender_ = PolicyBlender(blend_steps_);
  blender_.begin();
  state_ = state;
  requested_velocity_ = {};
  automatic_return_ = false;
}

bool WbcFsm::requestMotion(const PositionCommand& applied) {
  return requestMotion(applied, 0.0, std::nullopt) == MotionAdmission::Accepted;
}

MotionAdmission WbcFsm::requestMotion(const PositionCommand& applied, double joint_error,
                                      std::optional<double> max_joint_error) {
  if (state_ != WbcState::LOCO_V2 || settling_) return MotionAdmission::Busy;
  if (max_joint_error && joint_error > *max_joint_error) return MotionAdmission::JointErrorExceeded;
  transition(WbcState::MOTION_TRACK, applied);
  return MotionAdmission::Accepted;
}

bool WbcFsm::requestLoco(const PositionCommand& applied, bool automatic) {
  if (state_ != WbcState::MOTION_TRACK) return false;
  transition(WbcState::LOCO_V2, applied);
  automatic_return_ = automatic;
  settling_ = true;
  steady_ticks_ = 0;
  return true;
}

void WbcFsm::stop(const std::string& reason) {
  if (state_ == WbcState::E_STOP) return;
  state_ = WbcState::E_STOP;
  stop_reason_ = reason;
  settling_ = false;
  blender_ = PolicyBlender(blend_steps_);
}

void WbcFsm::observeSteady(bool steady) {
  if (!settling_ || blender_.active()) return;
  steady_ticks_ = steady ? steady_ticks_ + 1 : 0;
  if (steady_ticks_ >= 10) settling_ = false;
}

std::array<double, 3> WbcFsm::velocity() const {
  if (state_ != WbcState::LOCO_V2 || settling_) return {};
  return requested_velocity_;
}

std::optional<double> WbcFsm::postReturnVx() const {
  if (!automatic_return_) return std::nullopt;
  const auto command = velocity();
  if (command == std::array<double, 3>{}) return std::nullopt;
  return command[0];
}

PositionCommand WbcFsm::command(const PositionCommand& desired) const {
  if (state_ != WbcState::E_STOP) return blender_.sample(source_, desired);
  auto damping = desired;
  damping.kp.fill(0.0);
  return damping;
}

void PostReturnMetrics::sample(double measured_vx, double commanded_vx) {
  ++steps_;
  vx_sum_ += measured_vx;
  const double error = measured_vx - commanded_vx;
  squared_error_sum_ += error * error;
}

std::optional<double> PostReturnMetrics::meanVx() const {
  if (steps_ == 0) return std::nullopt;
  return vx_sum_ / steps_;
}

std::optional<double> PostReturnMetrics::vxRmse() const {
  if (steps_ == 0) return std::nullopt;
  return std::sqrt(squared_error_sum_ / steps_);
}

}  // namespace g1::wholebody
