#pragma once

#include "deploy_config.hpp"
#include "obs_buffer.hpp"
#include "onnx_policy.hpp"

#include <Eigen/Geometry>
#include <mujoco/mujoco.h>

#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace g1 {
enum class State { STAND_UP, RL_WALK, E_STOP };
enum class StandupMode { Harness, Direct };
const char* stateName(State state);

struct JointBinding {
  int jnt_id = -1, qpos_adr = -1, dof_adr = -1, act_id = -1;
  double torque_limit = 0.0;
};

struct Evaluation {
  double walking_time = 0.0;
  std::array<double, 3> squared_error{};
  std::size_t samples = 0;
  double peak_saturation_ratio = 0.0;
  std::vector<double> inference_us;
  std::optional<double> max_foot_z;
  double swing_clearance_sum = 0.0;
  std::size_t swing_samples = 0;
  double peak_swing_clearance_sum = 0.0;
  std::size_t completed_swings = 0;
  std::size_t leg_saturated = 0, leg_torque_samples = 0;
  double peak_torque_util = 0.0, push_impulse_ns = 0.0;
  std::size_t all_saturated = 0;
  std::size_t power_samples = 0, torque_rate_samples = 0;  // 物理步数，与跟踪采样独立
  double speed_sum = 0.0, mech_power_sum = 0.0, squared_torque_rate_sum = 0.0;
  std::array<std::size_t, 2> stance_samples{};
  std::array<double, 2> normal_force_sum{};
  double foot_slip_sum = 0.0;
  std::size_t foot_slip_samples = 0;
};

struct StressOptions {
  double payload_mass = 0.0;
  std::string payload_body = "pelvis";
  std::array<double, 3> com_offset{};
  std::optional<double> friction;
  double kp_scale = 1.0, kd_scale = 1.0;
  double action_delay_ms = 0.0;
  double push_force = 0.0, push_dv = 0.0, push_interval = 3.0, push_duration = 0.15;
  std::string json_out;
};

class MujocoSim {
 public:
  MujocoSim(DeployConfig config, const std::string& model, const std::string& policy,
            StandupMode standup_mode, std::size_t debug_ticks = 0, StressOptions stress = {});
  // Scene and named joint bindings for the external multi-policy controller.
  MujocoSim(DeployConfig config, const std::string& model);
  void reset();
  void requestWalk();
  void emergencyStop(const std::string& reason);
  void pushPelvis();
  void setCommand(const std::array<double, 3>& command, bool clip = true);
  void step(bool headless);
  int runHeadless(double duration);
  int runGui(double duration);
  int runRecording(double duration, const std::string& output, const std::string& command_script);
  void printReport(const std::string& reason) const;

  State state() const { return state_; }
  mjModel* model() { return model_.get(); }
  mjData* data() { return data_.get(); }
  int pelvisBodyId() const { return pelvis_body_id_; }
  int freeQposAdr() const { return free_qpos_adr_; }
  int freeDofAdr() const { return free_dof_adr_; }
  const std::array<JointBinding, kJoints>& bindings() const { return joints_; }
  const std::array<double, 3>& command() const { return command_; }
  Eigen::Vector3d projectedGravity() const;
  Eigen::Vector3d bodyLinearVelocity() const;
  Eigen::Vector3d bodyAngularVelocity() const;
  bool fallen() const;
  std::vector<std::vector<float>> rawObservationTerms() const;
  const Evaluation& evaluation() const { return evaluation_; }
  std::optional<double> soleClearance(std::size_t foot) const;
  std::array<bool, 2> footStance() const;

 private:
  struct FootContact {
    bool stance = false;
    double normal_force = 0.0;
  };
  std::array<FootContact, 2> footContacts() const;
  void resolveMappings();
  void configureStress();
  void enterWalk();
  void applyExternalForces(bool headless);
  void applyVelocityPush(bool headless);
  double pushPeriod() const;
  void applyHarness();
  void applyPd();
  void printDebugTick() const;
  void sampleEvaluation();
  void sampleFeet();
  std::optional<double> groundHeight(const mjtNum* point) const;
  bool finiteState() const;
  Eigen::Quaterniond pelvisQuaternion() const;
  double tiltAngle() const;

  DeployConfig config_;
  std::unique_ptr<OnnxPolicy> policy_;
  ObsBuffer observations_;
  StandupMode standup_mode_;
  std::size_t debug_ticks_;
  StressOptions stress_;
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model_{nullptr, mj_deleteModel};
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data_{nullptr, mj_deleteData};
  std::array<JointBinding, kJoints> joints_{};  // 绑定表只用 SDK 序索引
  int pelvis_body_id_ = -1, free_joint_id_ = -1, free_qpos_adr_ = -1, free_dof_adr_ = -1;
  std::vector<int> terrain_geoms_;
  std::array<int, 2> foot_body_ids_{-1, -1};
  std::array<std::vector<int>, 2> sole_geoms_;
  std::array<bool, 2> seen_stance_{};
  std::array<std::optional<double>, 2> swing_peaks_{};
  std::array<bool, kJoints> leg_joints_{};
  State state_ = State::STAND_UP;
  JointArray initial_position_{}, desired_position_{}, policy_target_{};  // Policy 序
  JointArray previous_torque_{};  // SDK 序，rl_tick_ == 0 时跳过差分
  Action last_action_{};  // 上一次原始 ONNX 输出，不能改为处理后的 q_des
  std::size_t delay_steps_ = 0;
  std::deque<JointArray> pending_targets_;
  std::array<double, 3> command_{};
  bool walk_requested_ = false;
  std::size_t rl_tick_ = 0;
  double walk_start_time_ = 0.0, push_end_time_ = -1.0;
  double last_velocity_push_period_ = 0.0;
  std::string termination_reason_;
  Evaluation evaluation_;
};
}  // namespace g1
