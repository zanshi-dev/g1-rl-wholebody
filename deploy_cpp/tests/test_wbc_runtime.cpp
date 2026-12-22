#include "dc_motor.hpp"
#include "policy_registry.hpp"
#include "wbc_fsm.hpp"

#include <openssl/evp.h>
#include <yaml-cpp/yaml.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {
using namespace g1::wholebody;
namespace fs = std::filesystem;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, double tolerance, const char* message) {
  require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

void append(std::vector<unsigned char>& bytes, std::uint32_t x) {
  for (int offset = 0; offset < 32; offset += 8) bytes.push_back(static_cast<unsigned char>(x >> offset));
}

void appendFloat(std::vector<unsigned char>& bytes, float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(x));
  append(bytes, bits);
}

class TemporaryMotion {
 public:
  TemporaryMotion() : path_(fs::temp_directory_path() / ("g1_wbc_test_" + std::to_string(getpid()) + ".g1m")) {
    bytes_ = {'G', '1', 'M', 0};
    for (std::uint32_t word : {1, 3, 50}) append(bytes_, word);
    for (int block = 0; block < 2; ++block)
      for (int frame = 0; frame < 3; ++frame)
        for (int joint = 0; joint < 29; ++joint) appendFloat(bytes_, float(block * 10 + frame) + joint * 0.01f);
    for (int frame = 0; frame < 3; ++frame) {
      const double half_yaw = 0.2 + 0.1 * frame;
      for (float x : {float(std::cos(half_yaw)), 0.0f, 0.0f, float(std::sin(half_yaw))}) appendFloat(bytes_, x);
    }
    for (int frame = 0; frame < 3; ++frame)
      for (float x : {float(frame), 0.0f, 0.8f}) appendFloat(bytes_, x);
    std::array<unsigned char, 32> digest{};
    unsigned int size = 0;
    require(EVP_Digest(bytes_.data(), bytes_.size(), digest.data(), &size, EVP_sha256(), nullptr) == 1,
            "write test digest");
    bytes_.insert(bytes_.end(), digest.begin(), digest.end());
    write();
  }

  ~TemporaryMotion() {
    std::error_code ignored;
    fs::remove(path_, ignored);
    fs::remove(reportPath(), ignored);
  }

  const fs::path& path() const { return path_; }
  fs::path reportPath() const { return path_.parent_path() / (path_.stem().string() + ".json"); }
  void corrupt() { bytes_[20] ^= 1; write(); }

 private:
  void write() {
    std::ofstream out(path_, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes_.data()), bytes_.size());
    out.close();
    require(bool(out), "write test clip");
  }
  fs::path path_;
  std::vector<unsigned char> bytes_;
};

void testMotionSlot(const fs::path& root) {
  const auto template_path = root / "policies/v2_baseline_v2_seed42/params/deploy.yaml";
  const auto motion_config = g1::DeployConfig::loadMotion(template_path.string());
  require(motion_config.observationSize() == 273 && motion_config.observations[6].scale[0] == 0.05f,
          "BaselineV2 motor template uses the training tracking observation scales");
  TemporaryMotion fixture;
  auto clip = MotionClip::load(fixture.path());
  require(clip.frames() == 3, "G1M frame count");
  near(clip.jointPos(2)[28], 2.28, 1e-6, "G1M position layout");
  near(clip.jointVel(1)[2], 11.02, 1e-6, "G1M velocity layout");
  near(clip.anchorPos(2)[0], 2, 1e-6, "G1M anchor layout");
  fixture.corrupt();
  bool rejected = false;
  try { MotionClip::load(fixture.path()); }
  catch (const std::runtime_error& error) { rejected = std::string(error.what()).find("SHA-256") != std::string::npos; }
  require(rejected, "G1M integrity rejection");

  const auto assets = root / "deploy_cpp/tests/fixtures";
  MotionTrackSlot slot(g1::DeployConfig::load((assets / "motion_track_stub.yaml").string(), true),
                       (assets / "motion_track_stub.onnx").string());
  slot.addClip("test", std::move(clip));
  RobotObservation state;
  state.q = slot.nominal().target;
  state.pelvis = Eigen::Quaterniond(Eigen::AngleAxisd(2.31, Eigen::Vector3d::UnitZ()));
  state.angular.x() = 0.5;
  slot.begin("test", state.pelvis);
  auto target = state.q;
  target[slot.sdkIndex(0)] += 20.0 * slot.config().action_scale[0];
  const auto sync = slot.syncAction(target);
  require(sync.clipped_joints == 1 && sync.clipped[0] == 10.0, "bounded last_action reconstruction");
  const auto obs = slot.observe(state);
  require(obs.size() == 273, "motion input size");
  near(obs[64], 10, 1e-6, "motion last_action history");
  near(obs[93 + 29], 1, 1e-6, "motion position preview");
  near(obs[180 + 58], 12, 1e-6, "motion velocity preview");
  const std::array<float, 6> identity{1, 0, 0, 0, 1, 0};
  for (std::size_t i = 0; i < identity.size(); ++i) near(obs[267 + i], identity[i], 1e-6, "yaw-neutral entry");
  near(slot.infer(obs).raw_action[0], 0.5, 1e-6, "motion stub inference");
  slot.advance();
  require(!slot.finished(), "interior frame cannot complete playback");
  slot.advance();
  require(slot.finished(), "playback completes on reaching the last frame");
  const auto last = slot.observe(state);
  near(last[93], 2, 1e-6, "last reference");
  near(last[93 + 58], 2, 1e-6, "preview remains in clip");

  for (std::size_t p = 0; p < g1::kJoints; ++p) {
    const auto sdk = slot.sdkIndex(p);
    state.q[sdk] = 0.49 + p * 0.01;
    state.qdot[sdk] = 11.0 + p * 0.01;
  }
  const auto default_entry = slot.diagnoseEntry("test", state.q, state.qdot, 0);
  require(default_entry.start_frame == 0, "default entry keeps frame zero");
  near(default_entry.joint_max_rad, 0.49, 1e-6, "frame-zero max joint error");
  near(default_entry.qdot_l2_rads, std::sqrt(29.0), 5e-6, "frame-zero velocity norm");
  const auto matched = slot.diagnoseEntry("test", state.q, state.qdot, 40);
  require(matched.start_frame == 1, "velocity selects nearest phase despite slightly closer frame-zero position");
  near(matched.joint_max_rad, 0.51, 1e-6, "matched max joint error");
  near(matched.joint_l2_rad, 0.51 * std::sqrt(29.0), 1e-6, "matched joint L2 error");
  near(matched.qdot_l2_rads, 0, 5e-6, "matched velocity L2 error");
  slot.begin("test", state.pelvis, matched.start_frame);
  const auto phase_obs = slot.observe(state);
  near(phase_obs[93], 1, 1e-6, "preview begins at matched frame");
  for (std::size_t i = 0; i < identity.size(); ++i)
    near(phase_obs[267 + i], identity[i], 1e-6, "yaw alignment uses matched frame");
}

void testFsmAndMotor() {
  PositionCommand a, b;
  a.kp.fill(100);
  a.kd.fill(2);
  b.target.fill(0.8);
  b.kp.fill(200);
  b.kd.fill(4);
  WbcFsm fsm;
  fsm.setVelocity({0.3, 0, 0});
  require(fsm.velocity()[0] == 0.3 && fsm.requestMotion(a), "start motion from locomotion");
  require(fsm.velocity()[0] == 0 && fsm.state() == WbcState::MOTION_TRACK, "motion owns control");
  double previous = 0;
  for (int step = 0; step < 120; ++step) {
    const auto current = fsm.command(b);
    const double weight = 0.5 * (1.0 - std::cos(kPi * step / 120.0));
    near(current.target[0], 0.8 * weight, 1e-12, "500 Hz target cosine");
    near(current.kp[0], 100 + 100 * weight, 1e-12, "500 Hz Kp cosine");
    near(current.kd[0], 2 + 2 * weight, 1e-12, "500 Hz Kd cosine");
    require(current.target[0] >= previous && current.target[0] - previous < 0.011, "bounded per-step motion");
    previous = current.target[0];
    fsm.advance();
  }
  require(fsm.command(b).target == b.target && fsm.requestLoco(b), "motion end and exact return endpoint");
  fsm.setVelocity({0.4, 0, 0});
  for (int step = 0; step < 120; ++step) {
    require(fsm.velocity()[0] == 0, "no walking during return blend");
    fsm.observeSteady(true);
    fsm.advance();
  }
  for (int tick = 0; tick < 9; ++tick) fsm.observeSteady(true);
  require(fsm.settling() && fsm.velocity()[0] == 0, "zero-speed safety gate");
  fsm.observeSteady(true);
  require(!fsm.settling() && fsm.velocity()[0] == 0.4, "walking resumes after steady hold");
  require(!fsm.postReturnVx(), "manual return is excluded from automatic-return telemetry");
  fsm.stop("fall_detected");
  require(fsm.state() == WbcState::E_STOP && !fsm.requestMotion(a) && !fsm.requestLoco(a) &&
          fsm.command(b).kp[0] == 0 && fsm.command(b).kd[0] == b.kd[0], "latched damping E_STOP");

  WbcFsm hard(0);
  require(hard.requestMotion(a) && hard.command(b).target == b.target, "zero-step ablation");
  const auto drive = g1::clipMotorTorque(45, 12, 40, 45, 10);
  const auto brake = g1::clipMotorTorque(-45, 12, 40, 45, 10);
  require(drive.applied == 0 && drive.saturated && brake.applied == -40 && brake.saturated, "four-quadrant envelope");
}

void testPostReturnMetrics() {
  WbcFsm fsm(0);
  const PositionCommand posture;
  PostReturnMetrics metrics;
  const auto step = [&](double vx) {
    if (const auto command = fsm.postReturnVx()) metrics.sample(vx, *command);
  };
  fsm.setVelocity({0.9, 0, 0});
  step(0.9);
  require(fsm.requestMotion(posture) && fsm.requestLoco(posture, true), "automatic motion return");
  fsm.setVelocity({0.5, 0, 0});
  for (int tick = 0; tick < 9; ++tick) {
    fsm.observeSteady(true);
    step(0.9);
  }
  require(metrics.walkSeconds() == 0.0 && !metrics.meanVx() && !metrics.vxRmse(),
          "pre-return walking and gated commands do not produce samples");
  fsm.observeSteady(true);
  step(0.25);
  step(0.75);
  fsm.setVelocity({0.0, 0.2, 0.0});
  require(fsm.postReturnVx() && *fsm.postReturnVx() == 0.0, "lateral walking tracks a zero forward command");
  fsm.setVelocity({0.75, 0, 0});
  step(0.25);
  fsm.setVelocity({0.0, 0, 0});
  step(0.9);
  fsm.setVelocity({0.75, 0, 0});
  fsm.stop("test_stop");
  step(0.9);
  near(metrics.walkSeconds(), 0.006, 1e-12, "500 Hz sample duration");
  near(metrics.meanVx().value(), 1.25 / 3.0, 1e-12, "measured mean forward velocity");
  near(metrics.vxRmse().value(), std::sqrt(0.125), 1e-12, "RMSE against each effective velocity command");
}

void testEntryGate(const fs::path& root, const std::string& executable) {
  const auto baseline = root / "policies/v2_baseline_v2_seed42";
  const auto assets = root / "deploy_cpp/tests/fixtures";
  TemporaryMotion fixture;
  std::vector<std::string> arguments{
      executable, "--model", (root / "assets/g1/scene_29dof.xml").string(),
      "--loco-policy", (baseline / "exported/policy.onnx").string(),
      "--loco-config", (baseline / "params/deploy.yaml").string(),
      "--motion-policy", (assets / "motion_track_stub.onnx").string(),
      "--motion-config", (assets / "motion_track_stub.yaml").string(),
      "--motion", "test=" + fixture.path().string(), "--headless", "--duration", "2.0",
      "--cmd-script", "0:0,0,0;0.4:motion=test", "--entry-gate", "--entry-max-joint-err", "0.1",
      "--inference-timeout-ms", "1000", "--json-out", fixture.reportPath().string(),
  };
  std::vector<char*> argv;
  for (auto& argument : arguments) argv.push_back(argument.data());
  argv.push_back(nullptr);
  pid_t child = 0;
  require(posix_spawn(&child, executable.c_str(), nullptr, nullptr, argv.data(), environ) == 0,
          "launch entry gate simulation");
  int status = 0;
  pid_t waited;
  do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
  require(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "gated simulation survives");
  const auto report = YAML::LoadFile(fixture.reportPath().string());
  require(report["survived"].as<bool>() && report["final_state"].as<std::string>() == "LOCO_V2",
          "gated simulation stays in LOCO_V2");
  near(report["survived_s"].as<double>(), 2.0, 1e-12, "gated simulation reaches requested duration");
  require(report["transitions"].size() == 0 && report["entry_rejected"].as<bool>() &&
          report["entry_diagnostics"].size() == 1, "entry rejected without a state transition");
  const auto entry = report["entry_diagnostics"][0];
  require(entry["entry_rejected"].as<bool>() && entry["start_frame"].as<int>() == 0 &&
          entry["entry_rejection_reason"].as<std::string>() == "entry_max_joint_err_exceeded" &&
          entry["entry_joint_max_rad"].as<double>() > 0.1, "gate records the rejected entry and mismatch");
  require(report["inference"]["LOCO_V2"]["samples"].as<int>() == 100 &&
          report["inference"]["MOTION_TRACK"]["samples"].as<int>() == 0, "gate keeps locomotion control active");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string(argv[2]) == "--gate") {
      testEntryGate(argv[1], argv[3]);
      return 0;
    }
    require(argc == 2, "repository path required");
    testMotionSlot(argv[1]);
    testFsmAndMotor();
    testPostReturnMetrics();
    std::cout << "PASS: G1M, motion slot, phase matching, 500 Hz blending, FSM, E_STOP and return telemetry\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
