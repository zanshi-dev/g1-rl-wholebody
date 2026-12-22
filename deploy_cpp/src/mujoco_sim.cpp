#include "mujoco_sim.hpp"
#include "dc_motor.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace g1 {
namespace {
constexpr double kStandSeconds = 1.0;
constexpr double kStanceForce = 1.0;
constexpr double kSlipSupportForce = 20.0;
constexpr double kDirectHeight = 0.80;
constexpr double kHarnessHeight = 0.79;
constexpr double kTimeEpsilon = 1e-10;
// 仅在 motor 没有 ctrlrange 时使用实机兜底值；XML 的 50 Nm 限幅优先保留。
constexpr JointArray kHardwareTorque = {
    88, 88, 88, 139, 25, 25, 88, 88, 88, 139, 25, 25, 88, 25, 25,
    25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5};

void writeJsonString(std::ostream& out, const std::string& value) {
  constexpr char hex[] = "0123456789abcdef";
  out << '"';
  for (const unsigned char c : value) {
    if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
    else if (c < 0x20) out << "\\u00" << hex[c >> 4] << hex[c & 0x0F];
    else out << static_cast<char>(c);
  }
  out << '"';
}

double symmetricLimit(const mjtNum* bounds, const std::string& label) {
  if (!std::isfinite(bounds[0]) || !std::isfinite(bounds[1]) || bounds[0] >= 0.0 || bounds[1] <= 0.0)
    throw std::runtime_error(label + " must straddle zero with finite limits");
  return std::min(-bounds[0], bounds[1]);
}

bool isUnitTorqueMotor(const mjModel* m, int a) {
  if (m->actuator_trntype[a] != mjTRN_JOINT || m->actuator_dyntype[a] != mjDYN_NONE ||
      m->actuator_gaintype[a] != mjGAIN_FIXED || m->actuator_biastype[a] != mjBIAS_NONE ||
      std::abs(m->actuator_gainprm[a * mjNGAIN] - 1.0) > 1e-12 ||
      std::abs(m->actuator_gear[a * 6] - 1.0) > 1e-12)
    return false;
  for (int i = 1; i < 6; ++i)
    if (m->actuator_gear[a * 6 + i] != 0.0) return false;
  return true;
}

struct Gui {
  MujocoSim& sim;
  mjvCamera camera{};
  mjvOption option{};
  mjvScene scene{};
  mjrContext context{};
  GLFWwindow* window = nullptr;
  bool glfw_initialized = false;
  double mouse_x = 0.0, mouse_y = 0.0;

  explicit Gui(MujocoSim& simulation) : sim(simulation) {
    mjv_defaultCamera(&camera);
    mjv_defaultOption(&option);
    mjv_defaultScene(&scene);
    mjr_defaultContext(&context);
  }
  ~Gui() {
    // GL 资源释放必须早于销毁窗口与 OpenGL 上下文。
    mjr_freeContext(&context);
    mjv_freeScene(&scene);
    if (window) glfwDestroyWindow(window);
    if (glfw_initialized) glfwTerminate();
  }
  static Gui& get(GLFWwindow* window) {
    return *static_cast<Gui*>(glfwGetWindowUserPointer(window));
  }
  void initialize() {
    glfwSetErrorCallback([](int, const char* text) { std::cerr << "GLFW: " << text << '\n'; });
    if (!glfwInit()) throw std::runtime_error("glfwInit failed (headless machines: use --headless)");
    glfw_initialized = true;
    window = glfwCreateWindow(1280, 900, "G1 Sim2Sim", nullptr, nullptr);
    if (!window) throw std::runtime_error("GLFW window creation failed");
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(window, this);
    glfwSetKeyCallback(window, key);
    glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int, int, int) {
      auto& g = get(w);
      glfwGetCursorPos(w, &g.mouse_x, &g.mouse_y);
    });
    glfwSetCursorPosCallback(window, mouse);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double y) {
      auto& g = get(w);
      mjv_moveCamera(g.sim.model(), mjMOUSE_ZOOM, 0, -0.05 * y, &g.scene, &g.camera);
    });
    camera.azimuth = 135.0;
    camera.elevation = -20.0;
    camera.distance = 3.0;
    mjv_makeScene(sim.model(), &scene, 2000);
    mjr_makeContext(sim.model(), &context, mjFONTSCALE_150);
  }
  static void key(GLFWwindow* w, int key_code, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    auto& g = get(w);
    auto cmd = g.sim.command();
    switch (key_code) {
      case GLFW_KEY_ENTER: if (action == GLFW_PRESS) g.sim.requestWalk(); break;
      case GLFW_KEY_BACKSPACE: g.sim.emergencyStop("manual_e_stop"); break;
      case GLFW_KEY_R: if (action == GLFW_PRESS) g.sim.reset(); break;
      case GLFW_KEY_P: if (action == GLFW_PRESS) g.sim.pushPelvis(); break;
      case GLFW_KEY_W: cmd[0] += 0.1; break;
      case GLFW_KEY_S: cmd[0] -= 0.1; break;
      case GLFW_KEY_A: cmd[1] += 0.1; break;
      case GLFW_KEY_D: cmd[1] -= 0.1; break;
      case GLFW_KEY_Q: cmd[2] += 0.1; break;
      case GLFW_KEY_E: cmd[2] -= 0.1; break;
      case GLFW_KEY_SPACE: cmd.fill(0.0); break;
      case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
      default: return;
    }
    if (key_code == GLFW_KEY_R) cmd = g.sim.command();
    g.sim.setCommand(cmd);
  }
  static void mouse(GLFWwindow* w, double x, double y) {
    auto& g = get(w);
    int width = 0, height = 0;
    glfwGetWindowSize(w, &width, &height);
    const double dx = x - g.mouse_x, dy = y - g.mouse_y;
    g.mouse_x = x;
    g.mouse_y = y;
    if (height <= 0) return;
    const bool left = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    const bool middle = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    const bool right = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (!left && !middle && !right) return;
    const bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                       glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    const mjtMouse mode = right ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                              : left ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM;
    mjv_moveCamera(g.sim.model(), mode, dx / height, dy / height, &g.scene, &g.camera);
  }
  void render() {
    int width = 0, height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    if (width <= 0 || height <= 0) return;
    const auto* pelvis = sim.data()->xpos + 3 * sim.pelvisBodyId();
    std::copy(pelvis, pelvis + 3, camera.lookat);
    const mjrRect viewport{0, 0, width, height};
    mjv_updateScene(sim.model(), sim.data(), &option, nullptr, &camera, mjCAT_ALL, &scene);
    mjr_render(viewport, &scene, &context);
    const auto cmd = sim.command();
    const std::string status = std::string("State: ") + stateName(sim.state()) + "   t=" +
        std::to_string(sim.data()->time) + "\nCommand [vx vy wz]: " + std::to_string(cmd[0]) +
        "  " + std::to_string(cmd[1]) + "  " + std::to_string(cmd[2]);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, status.c_str(),
        "Enter: walk | WASDQE: velocity | Space: zero\nP: push | Backspace: E_STOP | R: reset | Esc: quit",
        &context);
    glfwSwapBuffers(window);
  }
};
}  // namespace

const char* stateName(State state) {
  switch (state) {
    case State::STAND_UP: return "STAND_UP";
    case State::RL_WALK: return "RL_WALK";
    case State::E_STOP: return "E_STOP";
  }
  return "UNKNOWN";
}

MujocoSim::MujocoSim(DeployConfig config, const std::string& model, const std::string& policy,
                     StandupMode standup_mode, std::size_t debug_ticks, StressOptions stress)
    : config_(std::move(config)), policy_(policy.empty() ? nullptr : std::make_unique<OnnxPolicy>(policy)),
      observations_(config_.observations),
      standup_mode_(standup_mode), debug_ticks_(debug_ticks), stress_(std::move(stress)) {
  char error[2048]{};
  model_.reset(mj_loadXML(model.c_str(), nullptr, error, sizeof(error)));
  if (!model_) throw std::runtime_error(std::string("MuJoCo model load failed: ") + error);
  const double xml_timestep = model_->opt.timestep;
  model_->opt.timestep = kPhysicsDt;
  resolveMappings();
  data_.reset(mj_makeData(model_.get()));
  if (!data_) throw std::runtime_error("mj_makeData failed");
  configureStress();
  std::cout << "MuJoCo " << mj_versionString() << ", ONNX Runtime " << Ort::GetVersionString() << '\n'
            << "Model timestep=" << xml_timestep << " s; forced physics_dt=" << kPhysicsDt
            << " s; step_dt=" << config_.step_dt << " s; decimation=" << config_.decimation << '\n';
  if (policy_) {
    std::cout << "Actor: obs [1,480] -> actions [1,29]; term-major histories (oldest -> newest)\n";
    for (const auto& term : config_.observations)
      std::cout << "  " << term.name << ": " << term.dimension() << " x " << term.history_length << '\n';
  }
  std::cout << "Pelvis body=" << pelvis_body_id_ << ", freejoint="
            << mj_id2name(model_.get(), mjOBJ_JOINT, free_joint_id_) << ", qpos_adr=" << free_qpos_adr_
            << ", dof_adr=" << free_dof_adr_ << '\n'
            << "Standup mode: " << (standup_mode_ == StandupMode::Direct ? "direct" : "harness") << '\n';
  reset();
}

MujocoSim::MujocoSim(DeployConfig config, const std::string& model)
    : MujocoSim(std::move(config), model, "", StandupMode::Direct) {}

void MujocoSim::configureStress() {
  auto* m = model_.get();
  for (const double value : {stress_.payload_mass, stress_.friction.value_or(0.0), stress_.kp_scale,
                             stress_.kd_scale, stress_.push_force, stress_.push_dv, stress_.action_delay_ms})
    if (!std::isfinite(value) || value < 0.0)
      throw std::invalid_argument("stress magnitudes and delay must be finite and nonnegative");
  if (stress_.push_force > 0.0 && stress_.push_dv > 0.0)
    throw std::invalid_argument("choose --push-force or --push-dv");
  if (!std::isfinite(stress_.push_interval) || stress_.push_interval < kPhysicsDt ||
      !std::isfinite(stress_.push_duration) || stress_.push_duration <= 0.0 ||
      (stress_.push_force > 0.0 && stress_.push_duration > stress_.push_interval))
    throw std::invalid_argument("invalid push interval or pulse duration");
  const double steps = stress_.action_delay_ms / (1000.0 * kPhysicsDt);
  const double rounded = std::round(steps);
  if (std::abs(steps - rounded) > 1e-9 || rounded >= static_cast<double>(pending_targets_.max_size()))
    throw std::invalid_argument("--action-delay-ms must be a nonnegative multiple of 2 ms");
  delay_steps_ = static_cast<std::size_t>(rounded);
  bool shift_com = false;
  for (const double value : stress_.com_offset) {
    if (!std::isfinite(value)) throw std::invalid_argument("CoM offset must be finite");
    shift_com |= value != 0.0;
  }
  if (stress_.payload_mass > 0.0 || shift_com) {
    const int body = mj_name2id(m, mjOBJ_BODY, stress_.payload_body.c_str());
    if (body <= 0 || m->body_mass[body] <= 0.0)
      throw std::runtime_error("payload requires a positive-mass body: " + stress_.payload_body);
    const double mass = m->body_mass[body] + stress_.payload_mass;
    const double ratio = mass / m->body_mass[body];
    // 对齐训练：惯量按质量比缩放，CoM 偏置在刚体局部系叠加。
    if (!std::isfinite(ratio)) throw std::invalid_argument("payload mass ratio overflows");
    for (int i = 0; i < 3; ++i) {
      auto& moment = m->body_inertia[3 * body + i];
      auto& center = m->body_ipos[3 * body + i];
      moment *= ratio;
      center += stress_.com_offset[i];
      if (!std::isfinite(moment) || !std::isfinite(center))
        throw std::invalid_argument("payload inertia or CoM overflows");
    }
    m->body_mass[body] = mass;
    if (shift_com) m->body_sameframe[body] = mjSAMEFRAME_NONE;
    mj_setConst(m, data_.get());
  }

  std::vector<bool> collidable(m->ngeom);
  for (int g = 0; g < m->ngeom; ++g) collidable[g] = m->geom_contype[g] || m->geom_conaffinity[g];
  for (int p = 0; p < m->npair; ++p) {
    const int a = m->pair_geom1[p], b = m->pair_geom2[p];
    collidable[a] = collidable[b] = true;
    if (stress_.friction && (m->geom_bodyid[a] == 0 || m->geom_bodyid[b] == 0))
      m->pair_friction[5 * p] = m->pair_friction[5 * p + 1] = *stress_.friction;
  }
  int robot_priority = 0;
  for (int g = 0; g < m->ngeom; ++g) {
    if (m->geom_bodyid[g] != 0) robot_priority = std::max(robot_priority, m->geom_priority[g]);
    else if (collidable[g]) terrain_geoms_.push_back(g);
  }
  if (stress_.friction) {
    if (terrain_geoms_.empty() || robot_priority == std::numeric_limits<int>::max())
      throw std::runtime_error("--friction requires world terrain and a usable contact priority");
    // 世界地形优先于机器人，避免等优先级取较大摩擦系数而掩盖低摩擦压测。
    for (int g = 0; g < m->ngeom; ++g) {
      if (m->geom_bodyid[g] != 0) continue;
      m->geom_friction[3 * g] = *stress_.friction;
      m->geom_priority[g] = std::max(m->geom_priority[g], robot_priority + 1);
    }
  }

  for (std::size_t s = 0; s < kJoints; ++s) {
    const auto& name = config_.joint_names[s];
    leg_joints_[s] = name.rfind("left_hip_", 0) == 0 || name.rfind("right_hip_", 0) == 0 ||
        name == "left_knee_joint" || name == "right_knee_joint" ||
        name.rfind("left_ankle_", 0) == 0 || name.rfind("right_ankle_", 0) == 0;
  }
  if (stress_.json_out.empty()) return;
  foot_body_ids_ = {mj_name2id(m, mjOBJ_BODY, "left_ankle_roll_link"),
                    mj_name2id(m, mjOBJ_BODY, "right_ankle_roll_link")};
  if (terrain_geoms_.empty() || foot_body_ids_[0] < 0 || foot_body_ids_[1] < 0 ||
      std::count(leg_joints_.begin(), leg_joints_.end(), true) != 12)
    throw std::runtime_error("--json-out requires world terrain, both ankle_roll_link bodies and 12 leg joints");
  for (int g = 0; g < m->ngeom; ++g) {
    if (!collidable[g]) continue;
    for (std::size_t f = 0; f < foot_body_ids_.size(); ++f) {
      for (int body = m->geom_bodyid[g]; body > 0; body = m->body_parentid[body]) {
        if (body != foot_body_ids_[f]) continue;
        if (m->geom_type[g] != mjGEOM_SPHERE && m->geom_type[g] != mjGEOM_BOX)
          throw std::runtime_error("sole clearance requires sphere or box collision pads");
        sole_geoms_[f].push_back(g);
        break;
      }
    }
  }
  if (sole_geoms_[0].empty() || sole_geoms_[1].empty())
    throw std::runtime_error("--json-out requires collision pads on both feet");
}

void MujocoSim::resolveMappings() {
  auto* m = model_.get();
  pelvis_body_id_ = mj_name2id(m, mjOBJ_BODY, "pelvis");
  if (pelvis_body_id_ < 0) throw std::runtime_error("missing pelvis body");
  for (int k = 0; k < m->body_jntnum[pelvis_body_id_]; ++k) {
    const int j = m->body_jntadr[pelvis_body_id_] + k;
    if (m->jnt_type[j] != mjJNT_FREE) continue;
    const char* name = mj_id2name(m, mjOBJ_JOINT, j);
    if (!name || free_joint_id_ != -1) throw std::runtime_error("pelvis must have exactly one named freejoint");
    free_joint_id_ = mj_name2id(m, mjOBJ_JOINT, name);
  }
  if (free_joint_id_ < 0 || m->jnt_bodyid[free_joint_id_] != pelvis_body_id_)
    throw std::runtime_error("failed to resolve pelvis freejoint");
  free_qpos_adr_ = m->jnt_qposadr[free_joint_id_];
  free_dof_adr_ = m->jnt_dofadr[free_joint_id_];
  std::set<int> bound_joints, bound_actuators;
  for (std::size_t s = 0; s < kJoints; ++s) {
    auto& b = joints_[s];
    const auto& name = config_.joint_names[s];
    b.jnt_id = mj_name2id(m, mjOBJ_JOINT, name.c_str());
    if (b.jnt_id < 0 || m->jnt_type[b.jnt_id] != mjJNT_HINGE || !bound_joints.insert(b.jnt_id).second)
      throw std::runtime_error("missing, duplicate, or non-hinge joint: " + name);
    b.qpos_adr = m->jnt_qposadr[b.jnt_id];
    b.dof_adr = m->jnt_dofadr[b.jnt_id];
    // 执行器顺序不能假定等于 XML joint 顺序或 SDK 顺序。
    for (int a = 0; a < m->nu; ++a) {
      if ((m->actuator_trntype[a] == mjTRN_JOINT || m->actuator_trntype[a] == mjTRN_JOINTINPARENT) &&
          m->actuator_trnid[2 * a] == b.jnt_id) {
        if (b.act_id >= 0) throw std::runtime_error("multiple actuators for " + name);
        b.act_id = a;
      }
    }
    if (b.act_id < 0 || !bound_actuators.insert(b.act_id).second)
      throw std::runtime_error("missing or duplicate actuator for " + name);
    const int a = b.act_id;
    // 显式 PD 直接写 Nm；拒绝内置位置伺服、非单位 gear/gain 或有内部动态的执行器。
    if (!isUnitTorqueMotor(m, a)) throw std::runtime_error("actuator must be a unit-gear torque motor: " + name);
    b.torque_limit = m->actuator_ctrllimited[a]
        ? symmetricLimit(m->actuator_ctrlrange + 2 * a, name + " ctrlrange") : kHardwareTorque[s];
    if (m->actuator_forcelimited[a])
      b.torque_limit = std::min(b.torque_limit, symmetricLimit(m->actuator_forcerange + 2 * a, name + " forcerange"));
    if (m->jnt_actfrclimited[b.jnt_id])
      b.torque_limit = std::min(b.torque_limit, symmetricLimit(m->jnt_actfrcrange + 2 * b.jnt_id, name + " actuatorfrcrange"));
    std::cout << "SDK[" << s << "] " << name << " -> joint=" << b.jnt_id << " qpos=" << b.qpos_adr
              << " dof=" << b.dof_adr << " actuator=" << a << " tau_max=" << b.torque_limit << " Nm\n";
  }
  if (bound_actuators.size() != static_cast<std::size_t>(m->nu))
    throw std::runtime_error("model contains unmapped actuators");
}

void MujocoSim::reset() {
  mj_resetData(model_.get(), data_.get());
  if (standup_mode_ == StandupMode::Direct) {
    // 训练重置边界：按已解析地址设置骨盆和 Policy 序关节，再刷新运动学。
    const std::array<mjtNum, 7> base{0, 0, kDirectHeight, 1, 0, 0, 0};
    std::copy(base.begin(), base.end(), data_->qpos + free_qpos_adr_);
    for (std::size_t p = 0; p < kJoints; ++p)
      data_->qpos[joints_[config_.joint_ids_map[p]].qpos_adr] = config_.default_joint_pos[p];
    mju_zero(data_->qvel, model_->nv);
  }
  mj_forward(model_.get(), data_.get());
  for (std::size_t p = 0; p < kJoints; ++p)
    initial_position_[p] = data_->qpos[joints_[config_.joint_ids_map[p]].qpos_adr];
  desired_position_ = initial_position_;
  last_action_.fill(0.0f);
  pending_targets_.clear();
  command_.fill(0.0);
  observations_.reset();
  state_ = State::STAND_UP;
  walk_requested_ = false;
  rl_tick_ = 0;
  walk_start_time_ = 0.0;
  push_end_time_ = -1.0;
  termination_reason_.clear();
  evaluation_ = {};
  seen_stance_.fill(false);
  swing_peaks_ = {};
  if (standup_mode_ == StandupMode::Direct) enterWalk();
  else std::cout << "State -> STAND_UP (1.0 s smooth interpolation with harness, then hold)\n";
}

void MujocoSim::setCommand(const std::array<double, 3>& command, bool clip) {
  for (std::size_t i = 0; i < command.size(); ++i) {
    if (!std::isfinite(command[i])) throw std::invalid_argument("command must be finite");
    command_[i] = clip ? config_.command_ranges[i].apply(command[i]) : command[i];
  }
}

void MujocoSim::requestWalk() {
  if (state_ == State::STAND_UP) walk_requested_ = true;
}

void MujocoSim::enterWalk() {
  // 切换发生在 mj_step 前。吊带及未结束的起立期推扰都不能跨过释放边界。
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  push_end_time_ = -1.0;
  observations_.reset();
  last_action_.fill(0.0f);
  policy_target_ = desired_position_;
  // 物理步队列预填站立 q_des，第一帧推理不改变延迟期间的站立目标。
  pending_targets_.assign(delay_steps_, desired_position_);
  last_velocity_push_period_ = 0.0;
  rl_tick_ = 0;
  walk_start_time_ = data_->time;
  state_ = State::RL_WALK;
  if (policy_) {
    std::cout << "State -> RL_WALK at t=" << data_->time << " s; pelvis_z="
              << data_->xpos[3 * pelvis_body_id_ + 2] << " m; tilt=" << tiltAngle() << " rad\n";
  }
}

void MujocoSim::emergencyStop(const std::string& reason) {
  if (state_ == State::E_STOP) return;
  termination_reason_ = reason;
  state_ = State::E_STOP;
  push_end_time_ = -1.0;
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  // 急停当下就切纯阻尼，不再保留上一物理步的 PD 力矩。
  applyPd();
  std::cout << "State -> E_STOP at t=" << data_->time << " s: " << reason
            << "; pelvis_z=" << data_->xpos[3 * pelvis_body_id_ + 2] << " m; tilt="
            << tiltAngle() << " rad\n";
}

void MujocoSim::pushPelvis() {
  if (state_ != State::E_STOP) {
    push_end_time_ = data_->time + 0.15;
    std::cout << "Pelvis push: world +Y, 100 N for 0.15 s\n";
  }
}

Eigen::Quaterniond MujocoSim::pelvisQuaternion() const {
  const auto* q = data_->qpos + free_qpos_adr_ + 3;  // MuJoCo 四元数顺序 w,x,y,z
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized();
}

Eigen::Vector3d MujocoSim::projectedGravity() const {
  // 共轭旋转世界单位重力至骨盆系；绕 yaw 旋转不改变倾斜角。
  return pelvisQuaternion().conjugate() * Eigen::Vector3d(0.0, 0.0, -1.0);
}

Eigen::Vector3d MujocoSim::bodyLinearVelocity() const {
  const auto* v = data_->qvel + free_dof_adr_;
  // freejoint 线速度是世界系，评测必须先转至机身系，且不输入 Actor。
  return pelvisQuaternion().conjugate() * Eigen::Vector3d(v[0], v[1], v[2]);
}

Eigen::Vector3d MujocoSim::bodyAngularVelocity() const {
  const auto* w = data_->qvel + free_dof_adr_ + 3;
  // mjJNT_FREE 的 qvel 后三维已经是机身系角速度，禁止重复旋转。
  return {w[0], w[1], w[2]};
}

double MujocoSim::tiltAngle() const {
  return std::acos(std::clamp(-projectedGravity().z(), -1.0, 1.0));
}

bool MujocoSim::fallen() const {
  if (tiltAngle() > 1.05) return true;
  const auto* pelvis = data_->xpos + 3 * pelvis_body_id_;
  const auto ground = groundHeight(pelvis);
  return ground && pelvis[2] - *ground < 0.35;
}

std::optional<double> MujocoSim::groundHeight(const mjtNum* point) const {
  if (terrain_geoms_.empty()) return 0.0;  // 仅无地形的测试模型
  std::optional<double> height;
  const mjtNum ray[] = {0, 0, -1};
  for (const int geom : terrain_geoms_) {
    const auto* position = data_->geom_xpos + 3 * geom;
    const auto* rotation = data_->geom_xmat + 9 * geom;
    const auto type = model_->geom_type[geom];
    double hit;
    if (type == mjGEOM_PLANE) {
      if (rotation[8] <= 0.0) continue;
      hit = position[2] - (rotation[2] * (point[0] - position[0]) +
                           rotation[5] * (point[1] - position[1])) / rotation[8];
    } else {
      const mjtNum origin[] = {point[0], point[1],
          std::max(point[2], position[2] + model_->geom_rbound[geom]) + 1.0};
      double distance;
      if (type == mjGEOM_MESH) distance = mj_rayMesh(model_.get(), data_.get(), geom, origin, ray);
      else if (type == mjGEOM_HFIELD) distance = mj_rayHfield(model_.get(), data_.get(), geom, origin, ray);
      else distance = mju_rayGeom(position, rotation, model_->geom_size + 3 * geom, origin, ray, type);
      if (distance < 0.0 || !std::isfinite(distance)) continue;
      hit = origin[2] - distance;
    }
    // 平地、坡面、台阶重叠时取同一 XY 处最高的静态表面。
    height = std::max(height.value_or(hit), hit);
  }
  return height;
}

bool MujocoSim::finiteState() const {
  for (int i = 0; i < model_->nq; ++i) if (!std::isfinite(data_->qpos[i])) return false;
  for (int i = 0; i < model_->nv; ++i) if (!std::isfinite(data_->qvel[i])) return false;
  return true;
}

std::vector<std::vector<float>> MujocoSim::rawObservationTerms() const {
  std::vector<std::vector<float>> terms;
  for (const auto& term : config_.observations) {
    std::vector<float> frame;
    frame.reserve(term.dimension());
    if (term.name == "base_ang_vel" || term.name == "projected_gravity") {
      const Eigen::Vector3d v = term.name == "base_ang_vel" ? bodyAngularVelocity() : projectedGravity();
      for (int i = 0; i < 3; ++i) frame.push_back(static_cast<float>(v[i]));
    } else if (term.name == "velocity_commands") {
      for (const double x : command_) frame.push_back(static_cast<float>(x));
    } else if (term.name == "last_action") {
      frame.assign(last_action_.begin(), last_action_.end());
    } else {
      for (std::size_t p = 0; p < kJoints; ++p) {
        const auto& b = joints_[config_.joint_ids_map[p]];
        const double x = term.name == "joint_pos_rel"
            ? data_->qpos[b.qpos_adr] - config_.default_joint_pos[p] : data_->qvel[b.dof_adr];
        frame.push_back(static_cast<float>(x));
      }
    }
    terms.push_back(std::move(frame));
  }
  return terms;
}

void MujocoSim::applyPd() {
  std::size_t saturated = 0;
  const bool motor_envelope = config_.velocity_limit && config_.saturation_effort;
  const bool walking = state_ == State::RL_WALK;
  const bool stopped = state_ == State::E_STOP;
  for (std::size_t p = 0; p < kJoints; ++p) {
    const int s = config_.joint_ids_map[p];
    const auto& b = joints_[s];
    // Kp/Kd 按 SDK 序；q_des 按 Policy 序。这里只有这一层显式 PD。
    const double qdot = data_->qvel[b.dof_adr];
    const double raw_tau = (stopped ? 0.0 :
        (stress_.kp_scale * config_.stiffness[s]) * (desired_position_[p] - data_->qpos[b.qpos_adr])) -
        ((stopped ? 1.0 : stress_.kd_scale) * config_.damping[s]) * qdot;
    const auto motor = clipMotorTorque(raw_tau, qdot, b.torque_limit,
        motor_envelope ? (*config_.saturation_effort)[s] : 0.0,
        motor_envelope ? (*config_.velocity_limit)[s] : 0.0);
    const double torque = motor.applied;
    data_->ctrl[b.act_id] = torque;
    const bool at_limit = motor.saturated;
    if (at_limit) ++saturated;
    if (walking) {
      // 用实际写入的力矩和同一物理步的关节速度计算功率，正负机械功均计入。
      evaluation_.mech_power_sum += std::abs(torque * qdot);
      if (rl_tick_ > 0) {
        const double rate = (torque - previous_torque_[s]) / kPhysicsDt;
        evaluation_.squared_torque_rate_sum += rate * rate;
      }
      previous_torque_[s] = torque;
      evaluation_.peak_torque_util = std::max(evaluation_.peak_torque_util,
                                             std::abs(torque) / b.torque_limit);
      if (leg_joints_[s]) {
        ++evaluation_.leg_torque_samples;
        if (at_limit) ++evaluation_.leg_saturated;
      }
    }
  }
  if (walking) {
    ++evaluation_.power_samples;
    if (rl_tick_ > 0) ++evaluation_.torque_rate_samples;
    evaluation_.all_saturated += saturated;
    evaluation_.peak_saturation_ratio = std::max(evaluation_.peak_saturation_ratio,
        static_cast<double>(saturated) / kJoints);
  }
}

void MujocoSim::applyHarness() {
  const auto* pos = data_->xpos + 3 * pelvis_body_id_;
  const auto* world_vel = data_->qvel + free_dof_adr_;
  const double mass = model_->body_subtreemass[pelvis_body_id_];
  const double weight = mass * std::max(0.0, -model_->opt.gravity[2]);
  auto* wrench = data_->xfrc_applied + 6 * pelvis_body_id_;
  // 吊带承担自重，用有上限的弹簧和阻尼约束骨盆平移。竖直方向只拉不推。
  for (int axis = 0; axis < 2; ++axis)
    wrench[axis] = mass * std::clamp(-20.0 * pos[axis] - 8.0 * world_vel[axis], -5.0, 5.0);
  wrench[2] = std::clamp(weight + mass * (50.0 * (kHarnessHeight - pos[2]) - 14.0 * world_vel[2]),
                         0.0, weight + 5.0 * mass);
  // xfrc_applied 使用世界系。恢复力矩拉正竖直轴，角速度阻尼抑制起立时的摆动。
  const auto orientation = pelvisQuaternion();
  const Eigen::Vector3d up = orientation * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d world_omega = orientation * bodyAngularVelocity();
  const Eigen::Vector3d torque = 1000.0 * up.cross(Eigen::Vector3d::UnitZ()) - 80.0 * world_omega;
  for (int axis = 0; axis < 3; ++axis) wrench[3 + axis] = std::clamp(torque[axis], -60.0, 60.0);
}

void MujocoSim::applyExternalForces(bool headless) {
  // 每步先清零，外力仅来自起立吊带或显式开启的推扰。
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  if (state_ == State::STAND_UP && standup_mode_ == StandupMode::Harness) applyHarness();
  if (state_ != State::E_STOP && data_->time + 1e-10 < push_end_time_)
    data_->xfrc_applied[6 * pelvis_body_id_ + 1] += 100.0;
  if (!headless || state_ != State::RL_WALK || stress_.push_force == 0.0) return;
  const double elapsed = rl_tick_ * kPhysicsDt;
  const double period = pushPeriod();
  if (period < 1.0 || elapsed - period * stress_.push_interval + kTimeEpsilon >= stress_.push_duration) return;
  // 以进入 RL_WALK 为时间原点，第一段窗口在一个 interval 后开始。
  const int direction = static_cast<int>(std::fmod(period - 1.0, 4.0));
  auto* wrench = data_->xfrc_applied + 6 * pelvis_body_id_;
  wrench[direction < 2 ? 1 : 0] += direction % 2 == 0 ? stress_.push_force : -stress_.push_force;
  evaluation_.push_impulse_ns += stress_.push_force * kPhysicsDt;
}

double MujocoSim::pushPeriod() const {
  return std::floor((rl_tick_ * kPhysicsDt + kTimeEpsilon) / stress_.push_interval);
}

void MujocoSim::applyVelocityPush(bool headless) {
  if (!headless || stress_.push_dv == 0.0) return;
  const double period = pushPeriod();
  if (period <= last_velocity_push_period_) return;
  last_velocity_push_period_ = period;
  const int direction = static_cast<int>(std::fmod(period - 1.0, 4.0));
  const double delta = direction % 2 == 0 ? stress_.push_dv : -stress_.push_dv;
  const double dx = direction < 2 ? 0.0 : delta;
  const double dy = direction < 2 ? delta : 0.0;
  const auto q = pelvisQuaternion();
  const double yaw = std::atan2(2.0 * (q.w()*q.z() + q.x()*q.y()), 1.0 - 2.0 * (q.y()*q.y() + q.z()*q.z()));
  // 与训练一样给根部线速度叠加水平 Δv，仅使用 yaw，保持 z 和角速度不变。
  auto* velocity = data_->qvel + free_dof_adr_;
  velocity[0] += std::cos(yaw) * dx - std::sin(yaw) * dy;
  velocity[1] += std::sin(yaw) * dx + std::cos(yaw) * dy;
}

void MujocoSim::printDebugTick() const {
  double max_q_rel = 0.0, max_action = 0.0, max_tau = 0.0;
  for (std::size_t p = 0; p < kJoints; ++p) {
    const auto& joint = joints_[config_.joint_ids_map[p]];
    max_q_rel = std::max(max_q_rel, std::abs(data_->qpos[joint.qpos_adr] - config_.default_joint_pos[p]));
    max_action = std::max(max_action, std::abs(static_cast<double>(last_action_[p])));
    max_tau = std::max(max_tau, std::abs(data_->ctrl[joint.act_id]));
  }
  const auto gravity = projectedGravity();
  const auto angular = bodyAngularVelocity();
  std::ostringstream line;
  line << std::fixed << std::setprecision(6)
       << "RL tick " << evaluation_.inference_us.size() << ": t=" << data_->time
       << " pelvis_z=" << data_->xpos[3 * pelvis_body_id_ + 2] << " tilt=" << tiltAngle()
       << " projected_gravity=[" << gravity.x() << ", " << gravity.y() << ", " << gravity.z() << ']'
       << " base_ang_vel=[" << angular.x() << ", " << angular.y() << ", " << angular.z() << ']'
       << " max_|q_rel|=" << max_q_rel << " max_|action|=" << max_action << " max_|tau|=" << max_tau;
  std::cout << line.str() << '\n';
}

void MujocoSim::sampleEvaluation() {
  const auto v = bodyLinearVelocity();
  const auto w = bodyAngularVelocity();
  const std::array<double, 3> measured = {v.x(), v.y(), w.z()};
  for (std::size_t i = 0; i < measured.size(); ++i) {
    const double error = measured[i] - command_[i];
    evaluation_.squared_error[i] += error * error;
  }
  ++evaluation_.samples;
  evaluation_.speed_sum += std::hypot(v.x(), v.y());
  evaluation_.walking_time = data_->time - walk_start_time_;
  if (foot_body_ids_[0] >= 0) sampleFeet();
}

std::array<MujocoSim::FootContact, 2> MujocoSim::footContacts() const {
  std::array<FootContact, 2> feet{};
  for (int i = 0; i < data_->ncon; ++i) {
    const auto& contact = data_->contact[i];
    if (contact.efc_address < 0 || contact.geom[0] < 0 || contact.geom[1] < 0) continue;
    const int other = model_->geom_bodyid[contact.geom[0]] == 0 ? contact.geom[1] :
                      model_->geom_bodyid[contact.geom[1]] == 0 ? contact.geom[0] : -1;
    if (other < 0) continue;
    for (std::size_t f = 0; f < sole_geoms_.size(); ++f) {
      const auto& pads = sole_geoms_[f];
      if (std::find(pads.begin(), pads.end(), other) == pads.end()) continue;
      mjtNum wrench[6]{};
      mj_contactForce(model_.get(), data_.get(), i, wrench);
      // 接触坐标系第一分量是法向力。保留旧净空的单接触支撑判据，同时累加多鞋底接触。
      feet[f].stance |= wrench[0] >= kStanceForce;
      feet[f].normal_force += std::max(0.0, wrench[0]);
    }
  }
  return feet;
}

std::array<bool, 2> MujocoSim::footStance() const {
  const auto feet = footContacts();
  return {feet[0].stance, feet[1].stance};
}

std::optional<double> MujocoSim::soleClearance(std::size_t foot) const {
  std::optional<double> clearance;
  const auto sample = [&](const std::array<mjtNum, 3>& point) {
    if (const auto ground = groundHeight(point.data())) {
      const double gap = point[2] - *ground;
      clearance = std::min(clearance.value_or(gap), gap);
    }
  };
  for (const int geom : sole_geoms_.at(foot)) {
    const auto* center = data_->geom_xpos + 3 * geom;
    const auto* size = model_->geom_size + 3 * geom;
    // 由碰撞体的世界变换扣除鞋底偏置，脚掌倾斜时也用真实底面。
    if (model_->geom_type[geom] == mjGEOM_SPHERE) {
      sample({center[0], center[1], center[2] - size[0]});
    } else {
      const auto* rotation = data_->geom_xmat + 9 * geom;
      for (int mask = 0; mask < 8; ++mask) {
        std::array<mjtNum, 3> corner{center[0], center[1], center[2]};
        for (int row = 0; row < 3; ++row)
          for (int axis = 0; axis < 3; ++axis)
            corner[row] += rotation[3 * row + axis] * size[axis] * ((mask & (1 << axis)) ? 1 : -1);
        sample(corner);
      }
    }
  }
  return clearance;
}

void MujocoSim::sampleFeet() {
  const auto feet = footContacts();
  for (std::size_t f = 0; f < foot_body_ids_.size(); ++f) {
    const double force = feet[f].normal_force;
    evaluation_.normal_force_sum[f] += force;
    if (force >= kSlipSupportForce) {
      ++evaluation_.stance_samples[f];
      mjtNum velocity[6]{};
      // 使用足端连杆原点的世界系 XY 线速度，角速度占前 3 个分量。
      mj_objectVelocity(model_.get(), data_.get(), mjOBJ_XBODY, foot_body_ids_[f], velocity, 0);
      evaluation_.foot_slip_sum += std::hypot(velocity[3], velocity[4]);
      ++evaluation_.foot_slip_samples;
    }
    const double z = data_->xpos[3 * foot_body_ids_[f] + 2];
    evaluation_.max_foot_z = std::max(evaluation_.max_foot_z.value_or(z), z);
    if (feet[f].stance) {
      seen_stance_[f] = true;
      if (swing_peaks_[f]) {
        evaluation_.peak_swing_clearance_sum += *swing_peaks_[f];
        ++evaluation_.completed_swings;
        swing_peaks_[f].reset();
      }
    } else if (const auto clearance = soleClearance(f)) {
      const double z_sole = std::max(0.0, *clearance);
      evaluation_.swing_clearance_sum += z_sole;
      ++evaluation_.swing_samples;
      // 完整周期必须从支撑离地再落地，评测首尾的截断段不计入峰值均值。
      if (seen_stance_[f]) swing_peaks_[f] = std::max(swing_peaks_[f].value_or(0.0), z_sole);
    }
  }
}

void MujocoSim::step(bool headless) {
  if (!policy_) throw std::logic_error("scene is controlled by an external policy runtime");
  if (!finiteState()) {
    emergencyStop("non_finite_state");
    throw std::runtime_error("MuJoCo state contains NaN/Inf");
  }
  if (state_ != State::E_STOP && fallen()) emergencyStop("fall_detected");
  if (state_ == State::STAND_UP) {
    const double t = std::clamp(data_->time / kStandSeconds, 0.0, 1.0);
    const double blend = t * t * (3.0 - 2.0 * t);
    for (std::size_t p = 0; p < kJoints; ++p)
      desired_position_[p] = initial_position_[p] + blend * (config_.default_joint_pos[p] - initial_position_[p]);
    if (data_->time + kTimeEpsilon >= kStandSeconds && (headless || walk_requested_)) enterWalk();
  }
  const bool walking = state_ == State::RL_WALK;
  if (walking) applyVelocityPush(headless);
  const bool inference_tick = walking && rl_tick_ % config_.decimation == 0;
  if (inference_tick) {
    try {
      const auto obs = observations_.push(rawObservationTerms());
      last_action_ = policy_->infer(obs);
      // 只延迟执行器目标；Actor 的 last_action 仍是上一步的原始策略输出。
      for (std::size_t p = 0; p < kJoints; ++p)
        policy_target_[p] = config_.action_clip[p].apply(
            static_cast<double>(last_action_[p]) * config_.action_scale[p] + config_.action_offset[p]);
      evaluation_.inference_us.push_back(policy_->lastInferenceUs());
    } catch (...) {
      emergencyStop("policy_error");
      throw;
    }
  }
  if (walking) {
    desired_position_ = policy_target_;
    if (delay_steps_ > 0) {
      pending_targets_.push_back(policy_target_);
      desired_position_ = pending_targets_.front();
      pending_targets_.pop_front();
    }
  }
  applyPd();
  if (inference_tick && evaluation_.inference_us.size() <= debug_ticks_) printDebugTick();
  applyExternalForces(headless);
  const double before = data_->time;
  mj_step(model_.get(), data_.get());
  // mj_step 后刷新运动学，确保跌倒判定/渲染使用同一时刻的 qpos 和 xpos。
  mj_forward(model_.get(), data_.get());
  if (!finiteState() || std::abs(data_->time - before - kPhysicsDt) > 1e-9) {
    emergencyStop("physics_error");
    throw std::runtime_error("MuJoCo physics became unstable or reset time");
  }
  if (walking) {
    sampleEvaluation();
    ++rl_tick_;
  }
  if (state_ != State::E_STOP && fallen()) emergencyStop("fall_detected");
}

void MujocoSim::printReport(const std::string& reason) const {
  std::array<std::optional<double>, 3> rmse;
  if (evaluation_.samples) {
    for (std::size_t i = 0; i < rmse.size(); ++i)
      rmse[i] = std::sqrt(evaluation_.squared_error[i] / evaluation_.samples);
  }
  std::optional<double> mean_us, p99_us;
  if (!evaluation_.inference_us.empty()) {
    auto sorted = evaluation_.inference_us;
    std::sort(sorted.begin(), sorted.end());
    mean_us = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
    p99_us = sorted[static_cast<std::size_t>(std::ceil(0.99 * sorted.size())) - 1];
  }

  std::cout << std::fixed << std::setprecision(6)
            << "=== Sim2Sim evaluation (RL_WALK samples only) ===\n"
            << "Survival time: " << evaluation_.walking_time << " s\n"
            << "Total simulation time: " << data_->time << " s\n"
            << "Termination reason: " << reason << '\n';
  if (evaluation_.samples) {
    std::cout << "Body-frame tracking RMSE [vx, vy, wz]: [";
    for (std::size_t i = 0; i < 3; ++i) {
      if (i) std::cout << ", ";
      std::cout << *rmse[i];
    }
    std::cout << "] (m/s, m/s, rad/s); samples=" << evaluation_.samples << '\n';
  } else {
    std::cout << "Body-frame tracking RMSE [vx, vy, wz]: N/A (no RL_WALK samples)\n";
  }
  if (mean_us) {
    std::cout << "ONNX inference mean/P99: " << *mean_us << " / " << *p99_us
              << " us; calls=" << evaluation_.inference_us.size() << '\n';
  } else {
    std::cout << "ONNX inference mean/P99: N/A (no calls)\n";
  }
  std::cout << "Peak torque saturation ratio: " << evaluation_.peak_saturation_ratio << " ("
            << 100.0 * evaluation_.peak_saturation_ratio << "% of 29 joints per physics step)\n";

  if (stress_.json_out.empty()) return;
  std::ofstream out(stress_.json_out);
  out.imbue(std::locale::classic());
  out << std::setprecision(10) << "{\n  \"termination\": ";
  writeJsonString(out, reason);
  const double absent = std::numeric_limits<double>::quiet_NaN();
  const auto average = [absent](double sum, std::size_t count) { return count == 0 ? absent : sum / count; };
  const auto metric = [&](const char* name, double value) {
    out << ",\n  \"" << name << "\": ";
    if (std::isfinite(value)) out << value;
    else out << "null";
  };
  metric("survival_s", evaluation_.walking_time);
  metric("rmse_vx", rmse[0].value_or(absent));
  metric("rmse_vy", rmse[1].value_or(absent));
  metric("rmse_wz", rmse[2].value_or(absent));
  metric("onnx_mean_us", mean_us.value_or(absent));
  metric("onnx_p99_us", p99_us.value_or(absent));
  metric("peak_torque_sat_ratio", evaluation_.peak_saturation_ratio);
  metric("mean_swing_foot_clearance_m", average(evaluation_.swing_clearance_sum, evaluation_.swing_samples));
  metric("mean_peak_swing_clearance_m", average(evaluation_.peak_swing_clearance_sum, evaluation_.completed_swings));
  metric("max_foot_z_m", evaluation_.max_foot_z.value_or(absent));
  metric("push_impulse_ns", evaluation_.push_impulse_ns);
  metric("leg_torque_sat_ratio", average(evaluation_.leg_saturated, evaluation_.leg_torque_samples));
  metric("peak_torque_util", evaluation_.peak_torque_util);
  const double mean_speed = average(evaluation_.speed_sum, evaluation_.samples);
  const double power = average(evaluation_.mech_power_sum, evaluation_.power_samples);
  const double weight = model_->body_subtreemass[pelvis_body_id_] * mju_norm3(model_->opt.gravity);
  // CoT = 平均绝对机械功率 / (含负载重量 × 平均机身平面速率)。
  metric("cot", mean_speed >= 0.3 && weight > 0.0 ? power / (weight * mean_speed) : absent);
  metric("mech_power_w", power);
  metric("torque_rate_rms", std::sqrt(average(evaluation_.squared_torque_rate_sum,
                                            evaluation_.torque_rate_samples * kJoints)));
  metric("all_torque_sat_ratio", average(evaluation_.all_saturated, evaluation_.power_samples * kJoints));
  const auto symmetryIndex = [absent](double left, double right) {
    // 左右差值除以左右均值。定步长使支撑样本数和法向力样本和分别等价于时间与冲量。
    return left + right > 0.0 ? 200.0 * std::abs(left - right) / (left + right) : absent;
  };
  metric("gait_si_duty_pct", symmetryIndex(evaluation_.stance_samples[0], evaluation_.stance_samples[1]));
  metric("gait_si_grf_pct", symmetryIndex(evaluation_.normal_force_sum[0], evaluation_.normal_force_sum[1]));
  metric("foot_slip_mps", average(evaluation_.foot_slip_sum, evaluation_.foot_slip_samples));
  out << "\n}\n";
  out.close();
  if (!out) throw std::runtime_error("cannot write evaluation JSON to " + stress_.json_out);
}

int MujocoSim::runHeadless(double duration) {
  std::cout << "Headless command=[" << command_[0] << ", " << command_[1] << ", " << command_[2]
            << "]; requested RL duration=" << duration << " s\n";
  try {
    while (state_ != State::E_STOP && evaluation_.walking_time + 1e-10 < duration) step(true);
  } catch (...) {
    printReport(termination_reason_.empty() ? "runtime_error" : termination_reason_);
    throw;
  }
  printReport(state_ == State::E_STOP ? termination_reason_ : "duration_reached");
  return state_ == State::E_STOP ? 2 : 0;
}

int MujocoSim::runGui(double duration) {
  Gui gui(*this);
  gui.initialize();
  std::cout << "GUI: Enter=walk, W/S=vx, A/D=vy, Q/E=wz, Space=zero, P=push, Backspace=E_STOP, R=reset\n";
  // 按墙钟时间推进固定 0.002 s 物理步；渲染不改变控制频率。
  auto last = std::chrono::steady_clock::now();
  double accumulator = 0.0;
  std::string reason = "window_closed";
  try {
    while (!glfwWindowShouldClose(gui.window)) {
      glfwPollEvents();
      const auto now = std::chrono::steady_clock::now();
      accumulator += std::chrono::duration<double>(now - last).count();
      last = now;
      // 暂停/拖动窗口后限制补帧，避免长时间阻塞交互；仿真步长始终不变。
      accumulator = std::min(accumulator, 0.1);
      while (accumulator >= kPhysicsDt) {
        step(false);
        accumulator -= kPhysicsDt;
        if (duration > 0.0 && evaluation_.walking_time + 1e-10 >= duration) {
          reason = "duration_reached";
          glfwSetWindowShouldClose(gui.window, GLFW_TRUE);
          break;
        }
      }
      gui.render();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  } catch (...) {
    printReport(termination_reason_.empty() ? "runtime_error" : termination_reason_);
    throw;
  }
  printReport(state_ == State::E_STOP ? termination_reason_ : reason);
  return state_ == State::E_STOP ? 2 : 0;
}
}  // namespace g1
