#pragma once

#include "deploy_config.hpp"

#include <array>
#include <filesystem>
#include <vector>

namespace g1::wholebody {

class MotionClip {
 public:
  using JointFrame = std::array<float, kJoints>;
  using Quaternion = std::array<float, 4>;
  using Position = std::array<float, 3>;

  static MotionClip load(const std::filesystem::path& path);

  std::size_t frames() const { return joint_pos_.size(); }
  const JointFrame& jointPos(std::size_t frame) const { return joint_pos_[frame]; }
  const JointFrame& jointVel(std::size_t frame) const { return joint_vel_[frame]; }
  const Quaternion& anchorQuat(std::size_t frame) const { return anchor_quat_[frame]; }
  const Position& anchorPos(std::size_t frame) const { return anchor_pos_[frame]; }

 private:
  std::vector<JointFrame> joint_pos_, joint_vel_;
  std::vector<Quaternion> anchor_quat_;
  std::vector<Position> anchor_pos_;
};

}  // namespace g1::wholebody
