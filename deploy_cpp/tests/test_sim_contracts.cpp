#include "mujoco_sim.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const std::string& label) {
  if (!value) throw std::runtime_error(label);
}
void near(double a, double b, double tolerance, const std::string& label) {
  require(std::isfinite(a) && std::abs(a - b) <= tolerance, label);
}

void requireZeroExternalForces(g1::MujocoSim& sim) {
  const auto* wrench = sim.data()->xfrc_applied;
  require(std::all_of(wrench, wrench + 6 * sim.model()->nbody, [](double x) { return x == 0.0; }),
          "all xfrc_applied components must be exactly zero in unperturbed RL_WALK");
}

struct TempDirectory {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
      ("g1_sim_contracts_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  TempDirectory() { std::filesystem::create_directory(path); }
  ~TempDirectory() { std::error_code error; std::filesystem::remove_all(path, error); }
};

void testHistory() {
  g1::RingBuffer ring(2, 3);
  const auto read = [&]() { std::vector<float> out; ring.appendFlattened(out); return out; };
  ring.push({1, 10});
  require(read() == std::vector<float>({1, 10, 1, 10, 1, 10}), "first frame must fill all history slots");
  ring.push({2, 20});
  require(read() == std::vector<float>({1, 10, 1, 10, 2, 20}), "second frame order");
  ring.push({3, 30});
  ring.push({4, 40});
  require(read() == std::vector<float>({2, 20, 3, 30, 4, 40}), "wrapped oldest -> newest order");
  ring.reset();
  ring.push({9, 90});
  require(read() == std::vector<float>({9, 90, 9, 90, 9, 90}), "reset must discard previous episode");

  const std::vector<g1::ObservationTerm> terms = {
      {"one", {2.0}, {{-1.0, 1.0}}, 3}, {"two", {1.0, 1.0}, {{-10.0, 10.0}, {-10.0, 10.0}}, 2}};
  g1::ObsBuffer obs(terms);
  require(obs.push({{4}, {3, 4}}) == std::vector<float>({2, 2, 2, 3, 4, 3, 4}), "clip before scale; term-major first frame");
  require(obs.push({{-4}, {5, 6}}) == std::vector<float>({2, 2, -2, 3, 4, 5, 6}), "heterogeneous independent history lengths");
  obs.reset();
  require(obs.push({{0}, {1, 2}}) == std::vector<float>({0, 0, 0, 1, 2, 1, 2}), "term reset refill");
  std::cout << "PASS: history refill, wrapping, reset, term-major layout, clip-before-scale\n";
}

void writeYaml(const std::filesystem::path& path, const YAML::Node& yaml) {
  std::ofstream out(path);
  out << yaml;
}

void testConfig(const std::filesystem::path& root, const TempDirectory& temp) {
  const auto source = root / "policies/day1_smoke/params/deploy.yaml";
  auto yaml = YAML::LoadFile(source.string());
  yaml["joint_ids_map"][1] = yaml["joint_ids_map"][0].as<int>();
  const auto path = temp.path / "invalid.yaml";
  writeYaml(path, yaml);
  bool rejected = false;
  try { g1::DeployConfig::load(path.string()); } catch (const std::exception&) { rejected = true; }
  require(rejected, "duplicate SDK mapping must fail");
  yaml = YAML::LoadFile(source.string());
  YAML::Node names(YAML::NodeType::Sequence);
  for (std::size_t s = 0; s < g1::kJoints; ++s) names.push_back("custom_" + std::to_string(s));
  yaml["joint_names"] = names;
  yaml["actions"]["JointPositionAction"]["clip"]["custom_.*"].push_back(-0.5);
  yaml["actions"]["JointPositionAction"]["clip"]["custom_.*"].push_back(0.5);
  writeYaml(path, yaml);
  const auto c = g1::DeployConfig::load(path.string());
  require(c.joint_names[6] == "custom_6" && c.decimation == 10 && c.observationSize() == 480,
          "explicit joint names and timing");
  near(c.action_clip[1].apply(9), 0.5, 0, "regex action clip");
  require(!c.velocity_limit && !c.saturation_effort, "legacy YAML has no motor envelope");
  for (std::size_t s = 0; s < g1::kJoints; ++s) {
    yaml["velocity_limit"].push_back(10.0 + s);
    yaml["saturation_effort"].push_back(20.0 + s);
  }
  writeYaml(path, yaml);
  const auto motor = g1::DeployConfig::load(path.string());
  near(motor.velocity_limit.value()[6], 16.0, 0, "motor velocity limit uses SDK order");
  near(motor.saturation_effort.value()[6], 26.0, 0, "motor saturation effort uses SDK order");
  const auto requireMotorConfigError = [&](const YAML::Node& invalid, const std::string& message) {
    writeYaml(path, invalid);
    try {
      g1::DeployConfig::load(path.string());
    } catch (const std::runtime_error& error) {
      require(std::string(error.what()).find(message) != std::string::npos, "unexpected motor YAML error");
      return;
    }
    require(false, "invalid motor YAML must be rejected");
  };
  for (const char* field : {"velocity_limit", "saturation_effort"}) {
    auto invalid = YAML::Clone(yaml);
    invalid.remove(field);
    requireMotorConfigError(invalid, "must be configured together");
    for (const char* value : {".nan", ".inf", "-.inf", "0", "-1"}) {
      invalid = YAML::Clone(yaml);
      invalid[field][0] = value;
      requireMotorConfigError(invalid, field);
    }
  }
  std::cout << "PASS: real YAML dimensions, mapping validation, explicit names, action clip and paired finite motor limits\n";
}

std::filesystem::path makeModel(const TempDirectory& temp, bool missing_actuator, bool with_pair = false,
                                bool with_feet = false) {
  const auto path = temp.path / (with_pair ? "paired.xml" : missing_actuator ? "missing.xml" : "permuted.xml");
  std::ofstream out(path);
  out << "<mujoco><option timestep='0.01'/><worldbody>";
  if (with_pair) out << "<geom name='test_ground' type='plane' size='0 0 0.1'/>";
  if (with_feet) out << "<geom name='test_ground' type='plane' size='0 0 0.1' condim='1'/>";
  out << "<body name='dummy'><joint name='dummy_hinge'/><inertial pos='0 0 0' mass='1' diaginertia='1 1 1'/>";
  if (with_pair) out << "<geom name='dummy_geom' size='0.02'/>";
  out << "</body>"
      << "<body name='pelvis' pos='0 0 0.793'><joint name='nonstandard_free' type='free'/>"
      << "<inertial pos='0 0 0' mass='5' diaginertia='1 1 1'/>";
  if (with_feet)
    out << "<body name='left_ankle_roll_link' pos='0 0 -0.785'>"
        << "<geom pos='0.03 0 0' size='0.02' condim='1'/>"
        << "<geom pos='-0.03 0 0' size='0.02' condim='1'/></body>"
        << "<body name='right_ankle_roll_link' pos='0 0 -0.70'>"
        << "<geom size='0.02' condim='1'/></body>";
  // 关节顺序反转，前置非受控关节，freejoint 地址也不再为零。
  for (int s = 28; s >= 0; --s)
    out << "<body name='link_" << s << "'><joint name='" << g1::sdkJointNames()[s]
        << "'/><inertial pos='0 0 0' mass='0.1' diaginertia='0.1 0.1 0.1'/></body>";
  out << "</body></worldbody><actuator>";
  for (int a = 0; a < 29 - (missing_actuator ? 1 : 0); ++a) {
    const int s = (a * 7) % 29;
    out << "<motor joint='" << g1::sdkJointNames()[s] << "'";
    if (s != 0) out << " ctrlrange='-88 88'";
    if (s == 1) out << " forcerange='-12 12'";
    out << "/>";
  }
  out << "</actuator>";
  if (with_pair)
    out << "<contact><pair geom1='test_ground' geom2='dummy_geom' friction='0.8 0.9 0.005 0.002 0.002'/></contact>";
  out << "</mujoco>";
  return path;
}

void testPhysics(const std::filesystem::path& root, const TempDirectory& temp) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  const auto policy_path = (root / "policies/day1_smoke/exported/policy.onnx").string();
  // 非均匀动作缩放可检测误用 SDK 下标或重复缩放；clip 限制处理后的目标位置。
  for (std::size_t p = 0; p < g1::kJoints; ++p) config.action_scale[p] = 0.01 * (p + 1);
  config.action_clip[0] = {-0.02, 0.02};
  g1::MujocoSim sim(config, makeModel(temp, false).string(), policy_path, g1::StandupMode::Direct);
  auto* m = sim.model();
  auto* d = sim.data();
  require(sim.freeQposAdr() == 1 && sim.freeDofAdr() == 1, "freejoint addresses must be dynamic");
  near(m->opt.timestep, 0.002, 0, "force 500 Hz timestep");
  near(sim.bindings()[0].torque_limit, 88, 0, "hardware fallback without ctrlrange");
  near(sim.bindings()[1].torque_limit, 12, 0, "forcerange must constrain torque");
  const int qadr = sim.freeQposAdr(), vadr = sim.freeDofAdr();
  const auto verify_direct_reset = [&]() {
    require(sim.state() == g1::State::RL_WALK && d->time == 0.0 && sim.evaluation().inference_us.empty(),
            "direct reset must enter RL_WALK at t=0 before the first inference");
    const std::array<double, 7> expected_base{0, 0, 0.80, 1, 0, 0, 0};
    require(std::equal(expected_base.begin(), expected_base.end(), d->qpos + qadr), "direct base pose");
    near(d->xpos[3 * sim.pelvisBodyId() + 2], 0.80, 0, "direct reset refreshes kinematics");
    require(std::all_of(d->qvel, d->qvel + m->nv, [](double v) { return v == 0.0; }), "direct reset zero velocity");
    for (std::size_t p = 0; p < g1::kJoints; ++p) {
      const auto& binding = sim.bindings()[config.joint_ids_map[p]];
      near(d->qpos[binding.qpos_adr], config.default_joint_pos[p], 0, "direct reset policy pose");
    }
    requireZeroExternalForces(sim);
  };
  verify_direct_reset();
  const Eigen::Quaterniond yaw(Eigen::AngleAxisd(2.9, Eigen::Vector3d::UnitZ()));
  d->qpos[qadr + 3] = yaw.w(); d->qpos[qadr + 4] = yaw.x();
  d->qpos[qadr + 5] = yaw.y(); d->qpos[qadr + 6] = yaw.z();
  const auto world_v = yaw * Eigen::Vector3d(0.3, -0.2, 0.1);
  for (int i = 0; i < 3; ++i) { d->qvel[vadr + i] = world_v[i]; d->qvel[vadr + 3 + i] = i + 1; }
  mj_forward(m, d);
  require(!sim.fallen(), "large yaw alone must not cause fall");
  require((sim.projectedGravity() - Eigen::Vector3d(0, 0, -1)).norm() < 1e-12, "projected gravity ignores yaw");
  require((sim.bodyLinearVelocity() - Eigen::Vector3d(0.3, -0.2, 0.1)).norm() < 1e-12, "world -> body linear velocity");
  require((sim.bodyAngularVelocity() - Eigen::Vector3d(1, 2, 3)).norm() < 1e-12, "angular velocity must not rotate twice");
  const auto tilt = yaw * Eigen::Quaterniond(Eigen::AngleAxisd(1.06, Eigen::Vector3d::UnitX()));
  d->qpos[qadr + 3] = tilt.w(); d->qpos[qadr + 4] = tilt.x();
  d->qpos[qadr + 5] = tilt.y(); d->qpos[qadr + 6] = tilt.z();
  mj_forward(m, d);
  require(sim.fallen(), "tilt > 1.05 must trigger fall");
  sim.reset();
  d->qpos[qadr + 2] = 0.34;
  mj_forward(m, d);
  require(sim.fallen(), "pelvis height < 0.35 must trigger fall");
  sim.reset();
  sim.setCommand({0.3, 0.0, 0.0});
  for (std::size_t p = 0; p < g1::kJoints; ++p) {
    const auto& binding = sim.bindings()[config.joint_ids_map[p]];
    d->qpos[binding.qpos_adr] = config.default_joint_pos[p] + 0.001 * (p + 1);
    d->qvel[binding.dof_adr] = 0.01 * (config.joint_ids_map[p] + 1);
  }
  mj_forward(m, d);
  const auto raw = sim.rawObservationTerms();
  for (std::size_t t = 0; t < config.observations.size(); ++t) {
    if (config.observations[t].name == "joint_pos_rel")
      for (std::size_t p = 0; p < g1::kJoints; ++p) near(raw[t][p], 0.001 * (p + 1), 1e-7, "policy-order joint position");
    if (config.observations[t].name == "joint_vel_rel")
      for (std::size_t p = 0; p < g1::kJoints; ++p) near(raw[t][p], 0.01 * (config.joint_ids_map[p] + 1), 1e-7, "policy-order joint velocity");
  }
  g1::ObsBuffer obs(config.observations);
  g1::OnnxPolicy reference(policy_path);
  const auto action = reference.infer(obs.push(raw));
  g1::JointArray expected_tau{};
  for (std::size_t p = 0; p < g1::kJoints; ++p) {
    const int s = config.joint_ids_map[p];
    const auto& b = sim.bindings()[s];
    const double desired = config.action_clip[p].apply(action[p] * config.action_scale[p] + config.action_offset[p]);
    expected_tau[s] = std::clamp(config.stiffness[s] * (desired - d->qpos[b.qpos_adr]) -
        config.damping[s] * d->qvel[b.dof_adr], -b.torque_limit, b.torque_limit);
  }
  sim.step(true);
  require(sim.state() == g1::State::RL_WALK, "direct mode remains in RL_WALK on first tick");
  requireZeroExternalForces(sim);
  for (std::size_t s = 0; s < g1::kJoints; ++s)
    near(d->ctrl[sim.bindings()[s].act_id], expected_tau[s], 1e-8, "SDK gains / policy targets / actuator mapping PD");
  const auto after = sim.rawObservationTerms();
  for (std::size_t t = 0; t < config.observations.size(); ++t)
    if (config.observations[t].name == "last_action")
      for (std::size_t p = 0; p < g1::kJoints; ++p) near(after[t][p], action[p], 0, "last_action must contain raw network output");
  require(sim.evaluation().inference_us.size() == 1, "one initial inference");
  for (int i = 0; i < 9; ++i) {
    sim.step(true);
    requireZeroExternalForces(sim);
  }
  require(sim.evaluation().inference_us.size() == 1, "hold actions across decimation");
  sim.step(true);
  require(sim.evaluation().inference_us.size() == 2, "inference at tenth physics tick");
  sim.emergencyStop("test");
  for (std::size_t s = 0; s < g1::kJoints; ++s) {
    const auto& b = sim.bindings()[s];
    near(d->ctrl[b.act_id], std::clamp(-config.damping[s] * d->qvel[b.dof_adr], -b.torque_limit, b.torque_limit),
         1e-12, "E_STOP must apply only damping");
  }
  sim.reset();
  verify_direct_reset();
  bool rejected = false;
  try { g1::MujocoSim invalid(config, makeModel(temp, true).string(), policy_path, g1::StandupMode::Direct); }
  catch (const std::exception&) { rejected = true; }
  require(rejected, "missing actuator must fail startup");
  std::cout << "PASS: permuted joints/actuators, nonzero freejoint addresses, frames, falls, PD, decimation, E_STOP/reset, missing actuator\n";
}

void testHarness(const std::filesystem::path& root) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  g1::MujocoSim sim(config, (root / "assets/g1/scene_29dof.xml").string(),
                   (root / "policies/day1_smoke/exported/policy.onnx").string(), g1::StandupMode::Harness);
  auto* d = sim.data();
  const int pelvis = sim.pelvisBodyId();
  const auto tilt = [&]() { return std::acos(std::clamp(-sim.projectedGravity().z(), -1.0, 1.0)); };
  const auto check_supported = [&]() {
    require(sim.state() == g1::State::STAND_UP, "harness maintains STAND_UP");
    require(d->xfrc_applied[6 * pelvis + 2] > 0.0, "harness must support pelvis during STAND_UP");
    near(d->xpos[3 * pelvis + 2], 0.79, 0.02, "harness pelvis height");
    const double angle = tilt();
    if (angle >= 0.02)
      throw std::runtime_error("harness pelvis tilt " + std::to_string(angle) + " rad at t=" +
                               std::to_string(d->time) + " s exceeds 0.02 rad");
  };
  const auto check_release = [&](bool auto_walk) {
    require(tilt() < 0.05, "pelvis tilt at harness release must be below 0.05 rad");
    sim.step(auto_walk);
    require(sim.state() == g1::State::RL_WALK, "release must start RL_WALK");
    require(sim.evaluation().inference_us.size() == 1, "first inference must run on the release step");
    requireZeroExternalForces(sim);
    for (int i = 0; i < 20; ++i) {
      sim.step(auto_walk);
      require(sim.state() == g1::State::RL_WALK, "check multiple RL_WALK steps");
      requireZeroExternalForces(sim);
    }
  };

  // GUI 在 1 秒过后仍受支撑，按 Enter 后在下一物理步释放。
  for (int i = 0; i < 750; ++i) {
    sim.step(false);
    check_supported();
  }
  sim.requestWalk();
  check_release(false);

  // Headless 无需按键，在完整 500 步起立后启动第一帧推理。
  sim.reset();
  for (int i = 0; i < 500; ++i) {
    sim.step(true);
    check_supported();
  }
  near(d->time, 1.0, 1e-10, "automatic release time");
  check_release(true);
  std::cout << "PASS: harness height/tilt, GUI waiting, automatic release, exact zero RL external forces\n";
}

void testDelayAndPush(const std::filesystem::path& root, const TempDirectory& temp) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  config.action_offset[0] += 0.03;  // 区分站立目标预填与零动作 offset
  const auto policy_path = (root / "policies/day1_smoke/exported/policy.onnx").string();
  g1::StressOptions stress;
  stress.kp_scale = 0.85;
  stress.kd_scale = 1.15;
  stress.action_delay_ms = 10.0;  // 5 个物理步，小于单次策略周期
  stress.push_force = 3.0;
  stress.push_interval = 0.012;  // 6 个物理步
  stress.push_duration = 0.004;  // 2 个物理步
  g1::MujocoSim sim(config, makeModel(temp, false).string(), policy_path, g1::StandupMode::Direct, 0, stress);
  sim.setCommand({0.3, 0.0, 0.0});
  const auto* d = sim.data();
  g1::OnnxPolicy reference(policy_path);
  g1::ObsBuffer history(config.observations);
  std::vector<g1::Action> network_actions;
  const std::array<std::array<double, 2>, 4> expected_directions{{{0, 3}, {0, -3}, {3, 0}, {-3, 0}}};
  for (int tick = 0; tick <= 31; ++tick) {
    if (tick % config.decimation == 0) network_actions.push_back(reference.infer(history.push(sim.rawObservationTerms())));
    g1::JointArray expected_tau{};
    for (std::size_t p = 0; p < g1::kJoints; ++p) {
      const auto s = config.joint_ids_map[p];
      const auto& b = sim.bindings()[s];
      const double q_des = tick < 5 ? config.default_joint_pos[p] : config.action_clip[p].apply(
          network_actions[(tick - 5) / config.decimation][p] * config.action_scale[p] + config.action_offset[p]);
      expected_tau[s] = std::clamp(stress.kp_scale * config.stiffness[s] * (q_des - d->qpos[b.qpos_adr]) -
          stress.kd_scale * config.damping[s] * d->qvel[b.dof_adr], -b.torque_limit, b.torque_limit);
    }
    sim.step(true);
    require(sim.state() == g1::State::RL_WALK, "stress fixture should survive until the delayed action appears");
    for (std::size_t s = 0; s < g1::kJoints; ++s)
      near(d->ctrl[sim.bindings()[s].act_id], expected_tau[s], 1e-8, "queue and scaled PD actuator effort");
    const auto raw = sim.rawObservationTerms();
    for (std::size_t t = 0; t < config.observations.size(); ++t) {
      if (config.observations[t].name != "last_action") continue;
      require(std::equal(raw[t].begin(), raw[t].end(), network_actions.back().begin()),
              "delay must not change raw actor history");
    }
    if (tick < 6 || tick % 6 >= 2) {
      requireZeroExternalForces(sim);
    } else {
      const auto direction = expected_directions[(tick / 6 - 1) % 4];
      const auto* wrench = d->xfrc_applied + 6 * sim.pelvisBodyId();
      near(wrench[0], direction[0], 0, "pulse x direction and magnitude");
      near(wrench[1], direction[1], 0, "pulse y direction and magnitude");
      for (int i = 2; i < 6; ++i) near(wrench[i], 0, 0, "pulse must be horizontal with no applied torque");
    }
  }
  near(sim.evaluation().push_impulse_ns, 0.06, 1e-12, "actual integrated force-pulse impulse");
  sim.reset();
  for (int i = 0; i < 8; ++i) {
    sim.step(false);
    requireZeroExternalForces(sim);
    if (i < 5)
      for (const auto& b : sim.bindings()) near(d->ctrl[b.act_id], 0, 1e-10, "reset must prime the standing targets");
  }
  std::cout << "PASS: 10 ms physical-step target delay, standing prefill, raw action history, gain scales and force impulse\n";
}

void testVelocityPushAndSaturation(const std::filesystem::path& root, const TempDirectory& temp) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  const auto policy = (root / "policies/day1_smoke/exported/policy.onnx").string();
  const auto model = makeModel(temp, false).string();
  g1::StressOptions stress;
  stress.kp_scale = 0.0;
  stress.kd_scale = 0.0;
  stress.push_dv = 0.5;
  stress.push_interval = 0.012;
  g1::MujocoSim sim(config, model, policy, g1::StandupMode::Direct, 0, stress);
  sim.data()->qpos[sim.freeQposAdr() + 3] = std::sqrt(0.5);
  sim.data()->qpos[sim.freeQposAdr() + 6] = std::sqrt(0.5);
  mj_forward(sim.model(), sim.data());
  const auto* v = sim.data()->qvel + sim.freeDofAdr();
  for (int tick = 0; tick <= 13; ++tick) {
    sim.step(true);
    near(v[0], tick >= 6 && tick < 12 ? -0.5 : 0.0, 1e-10, "yaw-aligned instantaneous push");
    near(v[1], 0.0, 1e-10, "90-degree yaw push has no world y component");
    near(v[2], (tick + 1) * g1::kPhysicsDt * sim.model()->opt.gravity[2], 1e-10, "push preserves ballistic z");
    requireZeroExternalForces(sim);
  }
  near(sim.evaluation().push_impulse_ns, 0.0, 0, "velocity push is not a force impulse");

  config.stiffness.fill(0.0);
  config.damping.fill(0.0);
  const auto& names = g1::sdkJointNames();
  const auto leg = std::find(names.begin(), names.end(), "left_hip_pitch_joint") - names.begin();
  const auto arm = std::find(names.begin(), names.end(), "left_elbow_joint") - names.begin();
  config.damping[leg] = config.damping[arm] = 4.0;
  g1::MujocoSim sat(config, model, policy, g1::StandupMode::Direct);
  for (auto s : {leg, arm}) sat.data()->qvel[sat.bindings()[s].dof_adr] = 100.0;
  sat.step(true);
  mju_zero(sat.data()->qvel, sat.model()->nv);
  sat.step(true);
  const auto& e = sat.evaluation();
  require(e.leg_saturated == 1 && e.leg_torque_samples == 24, "leg saturation counts exclude arms and include all steps");
  near(e.peak_saturation_ratio, 2.0 / 29.0, 1e-12, "peak per-step saturation");
  near(e.peak_torque_util, 1.0, 0, "post-clip max torque utilization");
  std::cout << "PASS: one-shot horizontal velocity pushes and separate leg/peak torque metrics\n";
}

void testMotorEnvelope(const std::filesystem::path& root, const TempDirectory& temp) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  const auto policy = (root / "policies/day1_smoke/exported/policy.onnx").string();
  config.velocity_limit.emplace().fill(20.0);
  config.saturation_effort.emplace().fill(40.0);
  constexpr std::size_t sdk = 1;  // fixture 的 actuator 力矩上限为 12 Nm
  (*config.velocity_limit)[sdk] = 10.0;
  (*config.saturation_effort)[sdk] = 8.0;
  config.action_scale.fill(0.0);
  config.action_offset = config.default_joint_pos;
  config.stiffness.fill(0.0);
  config.stiffness[sdk] = 100.0;
  config.damping.fill(0.0);
  const auto p = std::find(config.joint_ids_map.begin(), config.joint_ids_map.end(), sdk)
      - config.joint_ids_map.begin();
  g1::MujocoSim sim(config, makeModel(temp, false).string(), policy, g1::StandupMode::Direct);
  const auto& joint = sim.bindings()[sdk];
  for (const auto& test : std::array<std::array<double, 3>, 8>{{
           {5, 1, 4}, {5, -1, -12}, {-5, -1, -4}, {-5, 1, 12},
           {15, 1, 0}, {-15, -1, 0}, {10, 0, 0}, {0, 1, 8}}}) {
    sim.reset();
    const auto [velocity, error, expected] = test;
    sim.data()->qvel[joint.dof_adr] = velocity;
    sim.data()->qpos[joint.qpos_adr] = config.default_joint_pos[p] - error;
    sim.step(true);
    near(sim.data()->ctrl[joint.act_id], expected, 1e-12, "four-quadrant motor torque");
    require(sim.evaluation().all_saturated == static_cast<std::size_t>(error != 0),
            "only a nonzero torque request at the envelope counts as saturated");
  }
  config.velocity_limit.reset();
  config.saturation_effort.reset();
  g1::MujocoSim legacy(config, makeModel(temp, false).string(), policy, g1::StandupMode::Direct);
  legacy.data()->qvel[joint.dof_adr] = 15.0;
  legacy.data()->qpos[joint.qpos_adr] -= 1.0;
  legacy.step(true);
  near(legacy.data()->ctrl[joint.act_id], 12, 0, "omitting both motor fields keeps fixed-effort clipping");
  std::cout << "PASS: four motor quadrants, zero-drive overspeed, SDK indexing and legacy torque cap\n";
}

void testLocomotionMetrics(const std::filesystem::path& root, const TempDirectory& temp) {
  auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  const auto policy = (root / "policies/day1_smoke/exported/policy.onnx").string();
  config.stiffness.fill(0.0);
  config.damping.fill(0.0);
  config.damping[0] = 2.0;
  g1::StressOptions stress;
  stress.json_out = (temp.path / "locomotion_metrics.json").string();
  stress.payload_mass = 3.0;
  g1::MujocoSim sim(config, makeModel(temp, false, false, true).string(), policy, g1::StandupMode::Direct, 0, stress);
  const auto sample = [&](double speed, double qdot) {
    sim.data()->qvel[sim.freeDofAdr()] = speed;
    sim.data()->qvel[sim.bindings()[0].dof_adr] = qdot;
    mj_forward(sim.model(), sim.data());
    sim.step(true);
    require(sim.state() == g1::State::RL_WALK, "metric fixture must stay upright");
    sim.printReport("duration_reached");
    return YAML::LoadFile(stress.json_out);
  };
  auto result = sample(0.2, 2.0);
  require(sim.evaluation().power_samples == 1 && sim.evaluation().torque_rate_samples == 0,
          "first RL step samples power but has no torque-rate sample");
  require(result["cot"].IsNull() && result["torque_rate_rms"].IsNull(),
          "slow CoT and first-step torque rate are undefined");
  near(result["mech_power_w"].as<double>(), 8, 1e-12, "first-step absolute mechanical power");
  double two_pad_force = 0.0;
  require(sim.data()->ncon == 2, "fixture must load two pads on the same foot");
  for (int contact = 0; contact < sim.data()->ncon; ++contact) {
    mjtNum wrench[6]{};
    mj_contactForce(sim.model(), sim.data(), contact, wrench);
    require(wrench[0] > 0.0, "each pad must contribute to GRF");
    two_pad_force += wrench[0];
  }
  near(sim.evaluation().normal_force_sum[0], two_pad_force, 1e-12, "GRF sums all contacts of the stance foot");
  result = sample(0.8, 4.0);
  require(sim.evaluation().power_samples == 2 && sim.evaluation().torque_rate_samples == 1,
          "second RL step samples power and torque rate");
  near(result["mech_power_w"].as<double>(), 20, 1e-12, "mean absolute mechanical power");
  const double weight = sim.model()->body_subtreemass[sim.pelvisBodyId()] * 9.81;
  near(result["cot"].as<double>(), 20.0 / (weight * 0.5), 1e-9, "CoT uses loaded weight and mean speed");
  near(result["torque_rate_rms"].as<double>(), (4.0 / g1::kPhysicsDt) / std::sqrt(g1::kJoints),
       1e-6, "torque-rate RMS across joint and step samples");
  near(result["all_torque_sat_ratio"].as<double>(), 0, 0, "all-joint saturation ratio");
  near(result["gait_si_duty_pct"].as<double>(), 200, 1e-12, "one-sided duty SI");
  near(result["gait_si_grf_pct"].as<double>(), 200, 1e-12, "one-sided normal GRF SI");
  near(result["foot_slip_mps"].as<double>(), 0.5, 1e-9, "mean world XY foot speed during loaded support");
  require(sim.evaluation().foot_slip_samples == 2 && sim.evaluation().normal_force_sum[0] >= 40 &&
          sim.evaluation().normal_force_sum[1] == 0, "only loaded support foot contributes slip");
  sim.emergencyStop("test_stop");
  sim.step(true);
  require(sim.evaluation().power_samples == 2 && sim.evaluation().torque_rate_samples == 1,
          "E_STOP steps do not sample power or torque rate");
  sim.reset();
  // 轻触地面的双鞋垫仍计入旧净空支撑，但单足载荷不足 20 N。
  const double gravity = sim.model()->opt.gravity[2];
  sim.model()->opt.gravity[2] = -1.0;
  sim.data()->qpos[sim.freeQposAdr() + 2] += 0.00498;
  result = sample(0.0, 0.0);
  const auto light_force = sim.evaluation().normal_force_sum[0];
  require(sim.footStance()[0] && light_force >= 1.0 && light_force < 20.0,
          "light-contact fixture must satisfy the legacy stance threshold but not the loaded threshold");
  require(result["gait_si_duty_pct"].IsNull() && result["foot_slip_mps"].IsNull(),
          "light contacts must not count for duty SI or foot slip");
  near(result["gait_si_grf_pct"].as<double>(), 200.0, 0, "GRF SI still uses all contact forces");
  sim.model()->opt.gravity[2] = gravity;
  sim.reset();
  sim.data()->qpos[sim.freeQposAdr() + 2] += 0.20;
  result = sample(0.1, 1.0);
  require(result["gait_si_duty_pct"].IsNull() && result["gait_si_grf_pct"].IsNull() &&
          result["foot_slip_mps"].IsNull() && result["torque_rate_rms"].IsNull(),
          "reset discards previous torque and contact statistics");
  std::cout << "PASS: deterministic mechanical CoT, torque rate, gait symmetry and loaded foot slip\n";
}

void testPayloadFrictionAndJson(const std::filesystem::path& root, const TempDirectory& temp) {
  const auto config = g1::DeployConfig::load((root / "policies/day1_smoke/params/deploy.yaml").string());
  const auto model_path = (root / "assets/g1/scene_29dof_rough.xml").string();
  const auto policy_path = (root / "policies/day1_smoke/exported/policy.onnx").string();
  char error[1024]{};
  const std::unique_ptr<mjModel, decltype(&mj_deleteModel)> nominal(
      mj_loadXML(model_path.c_str(), nullptr, error, sizeof(error)), mj_deleteModel);
  require(nominal != nullptr, error);
  g1::StressOptions stress;
  stress.payload_mass = 3.0;
  stress.com_offset = {0.01, -0.02, 0.03};
  stress.friction = 0.4;
  stress.json_out = (temp.path / "result.json").string();
  g1::MujocoSim sim(config, model_path, policy_path, g1::StandupMode::Direct, 0, stress);
  const auto* m = sim.model();
  auto* d = sim.data();
  const int pelvis = mj_name2id(m, mjOBJ_BODY, "pelvis");
  const int floor = mj_name2id(m, mjOBJ_GEOM, "floor");
  require(pelvis >= 0 && floor >= 0, "test requires pelvis and floor");
  near(m->body_mass[pelvis], nominal->body_mass[pelvis] + 3.0, 1e-12, "payload is on training-side pelvis");
  const double mass_ratio = m->body_mass[pelvis] / nominal->body_mass[pelvis];
  for (int i = 0; i < 3; ++i) {
    near(m->body_inertia[3 * pelvis + i], nominal->body_inertia[3 * pelvis + i] * mass_ratio,
         1e-12, "principal inertia scales with payload mass");
    near(m->body_ipos[3 * pelvis + i], nominal->body_ipos[3 * pelvis + i] + stress.com_offset[i],
         1e-12, "body-frame center of mass offset");
  }
  near(m->body_subtreemass[sim.pelvisBodyId()], nominal->body_subtreemass[sim.pelvisBodyId()] + 3.0, 1e-12,
       "payload must update model constants");
  const int step_geom = mj_name2id(m, mjOBJ_GEOM, "step_06cm");
  require(step_geom >= 0, "fixed terrain stairtread");
  int max_robot_priority = 0;
  for (int g = 0; g < m->ngeom; ++g)
    if (m->geom_bodyid[g] != 0) max_robot_priority = std::max(max_robot_priority, m->geom_priority[g]);
  for (int g = 0; g < m->ngeom; ++g) {
    if (m->geom_bodyid[g] == 0) {
      near(m->geom_friction[3 * g], 0.4, 0, "every world geom uses the requested friction");
      require(m->geom_priority[g] > max_robot_priority, "world geom priority must dominate every robot geom");
    }
  }
  const int root_adr = sim.freeQposAdr();
  const double standing = d->qpos[root_adr + 2] - *sim.soleClearance(0);
  const double step_top = m->geom_pos[3 * step_geom + 2] + m->geom_size[3 * step_geom + 2];
  const std::vector<mjtNum> q0(d->qpos, d->qpos + m->nq);
  const auto place = [&](double x, double z) {
    std::copy(q0.begin(), q0.end(), d->qpos);
    d->qpos[root_adr] = x;
    d->qpos[root_adr + 2] = z;
    mju_zero(d->qvel, m->nv);
    mj_forward(m, d);
  };
  place(0.0, standing);
  for (std::size_t foot = 0; foot < 2; ++foot)
    near(sim.soleClearance(foot).value(), 0.0, 0.002, "static both-foot sole clearance on floor");
  place(4.6, standing + step_top - 0.001);
  for (std::size_t foot = 0; foot < 2; ++foot)
    near(sim.soleClearance(foot).value(), 0.0, 0.002, "sole clearance relative to tread, not world height");
  bool touched_floor = false;
  for (int i = 0; i < d->ncon; ++i) {
    const auto& contact = d->contact[i];
    if (contact.geom[0] != step_geom && contact.geom[1] != step_geom) continue;
    touched_floor = true;
    near(contact.friction[0], 0.4, 1e-12, "effective contact friction, first tangent");
    near(contact.friction[1], 0.4, 1e-12, "effective contact friction, second tangent");
  }
  require(touched_floor && sim.footStance()[0] && sim.footStance()[1], "feet supported on a non-floor world geom");
  mju_zero(d->efc_force, d->nefc);
  require(!sim.footStance()[0] && !sim.footStance()[1], "geometric contacts below force threshold are not support");
  sim.reset();
  near(m->body_mass[pelvis], nominal->body_mass[pelvis] + 3.0, 1e-12, "reset must not add payload again");
  for (const double lift : {-0.001, 0.04, 0.08, -0.001, 0.06, 0.09, -0.001}) {
    place(4.6, standing + step_top + lift);
    sim.step(true);
    require(sim.state() == g1::State::RL_WALK, "short stress pose sequence must survive");
  }
  sim.printReport("duration_reached");
  const auto json = YAML::LoadFile(stress.json_out);
  require(json["termination"].as<std::string>() == "duration_reached", "JSON termination");
  near(json["survival_s"].as<double>(), 7 * g1::kPhysicsDt, 1e-12, "JSON survival");
  for (const char* key : {"rmse_vx", "rmse_vy", "rmse_wz", "onnx_mean_us", "onnx_p99_us",
                         "peak_torque_sat_ratio", "mean_swing_foot_clearance_m", "mean_peak_swing_clearance_m",
                         "max_foot_z_m", "push_impulse_ns", "leg_torque_sat_ratio", "peak_torque_util"})
    require(std::isfinite(json[key].as<double>()), std::string("non-finite or missing JSON metric: ") + key);
  const auto& eval = sim.evaluation();
  require(eval.completed_swings == 4, "two distinct complete swing peaks for each foot");
  near(json["mean_peak_swing_clearance_m"].as<double>(), 0.085, 0.002, "mean of the four individual swing peaks");
  near(json["mean_swing_foot_clearance_m"].as<double>(), eval.swing_clearance_sum / eval.swing_samples,
       1e-9, "JSON swing clearance");
  near(json["max_foot_z_m"].as<double>(), *eval.max_foot_z, 1e-9, "JSON peak foot link height");
  stress.json_out.clear();
  stress.payload_body = "dummy";
  g1::MujocoSim paired(config, makeModel(temp, false, true).string(), policy_path, g1::StandupMode::Direct, 0, stress);
  const int dummy = mj_name2id(paired.model(), mjOBJ_BODY, "dummy");
  require(dummy > 0 && paired.model()->npair == 1, "explicit pair and alternate payload body fixture");
  near(paired.model()->body_mass[dummy], 4.0, 1e-12, "payload override selects the named body");
  for (int i = 0; i < 3; ++i)
    near(paired.data()->xipos[3 * dummy + i] - paired.data()->xpos[3 * dummy + i],
         stress.com_offset[i], 1e-12, "alternate CoM also updates the inertial world pose");
  near(paired.model()->pair_friction[0], 0.4, 0.0, "explicit pair first sliding tangent");
  near(paired.model()->pair_friction[1], 0.4, 0.0, "explicit pair second sliding tangent");
  near(paired.model()->pair_friction[2], 0.005, 0.0, "explicit pair torsional friction is preserved");
  std::cout << "PASS: pelvis payload mass/inertia/CoM, world friction, force-based stance, static sole and swing peak metrics\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected repository root argument");
    const std::filesystem::path root(argv[1]);
    TempDirectory temp;
    testHistory();
    testConfig(root, temp);
    testPhysics(root, temp);
    testHarness(root);
    testDelayAndPush(root, temp);
    testVelocityPushAndSaturation(root, temp);
    testMotorEnvelope(root, temp);
    testLocomotionMetrics(root, temp);
    testPayloadFrictionAndJson(root, temp);
    std::cout << "All simulation contracts PASSED\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Contract test FAILED: " << error.what() << '\n';
    return 1;
  }
}
