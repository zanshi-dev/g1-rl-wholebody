#pragma once

#include "policy_blender.hpp"

#include <optional>
#include <string>

namespace g1::wholebody {

enum class WbcState { LOCO_V2, MOTION_TRACK, E_STOP, DAMPING_SETTLE, FALL_RECOVERY };
const char* stateName(WbcState state);
enum class MotionAdmission { Accepted, Busy, JointErrorExceeded };

class WbcFsm {
 public:
  explicit WbcFsm(int blend_steps = kBlendSteps) : blend_steps_(blend_steps), blender_(blend_steps) {}

  bool requestMotion(const PositionCommand& applied);
  MotionAdmission requestMotion(const PositionCommand& applied, double joint_error,
                                std::optional<double> max_joint_error);
  bool requestLoco(const PositionCommand& applied, bool automatic = false);
  void stop(const std::string& reason);
  void observeSteady(bool steady);
  void setVelocity(const std::array<double, 3>& command) { requested_velocity_ = command; }
  std::array<double, 3> velocity() const;
  std::optional<double> postReturnVx() const;

  PositionCommand command(const PositionCommand& desired) const;
  void advance() { blender_.advance(); }
  double progress() const { return blender_.weight(); }
  bool settling() const { return settling_; }
  WbcState state() const { return state_; }
  const std::string& stopReason() const { return stop_reason_; }

 private:
  void transition(WbcState state, const PositionCommand& applied);

  int blend_steps_;
  PolicyBlender blender_;
  PositionCommand source_;
  WbcState state_ = WbcState::LOCO_V2;
  std::array<double, 3> requested_velocity_{};
  std::string stop_reason_;
  bool settling_ = false;
  bool automatic_return_ = false;
  int steady_ticks_ = 0;
};

class PostReturnMetrics {
 public:
  void sample(double measured_vx, double commanded_vx);
  double walkSeconds() const { return static_cast<double>(steps_) / kPhysicsHz; }
  std::optional<double> meanVx() const;
  std::optional<double> vxRmse() const;

 private:
  std::size_t steps_ = 0;
  double vx_sum_ = 0.0, squared_error_sum_ = 0.0;
};

}  // namespace g1::wholebody
