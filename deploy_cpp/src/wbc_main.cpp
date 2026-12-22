#include "dc_motor.hpp"
#include "mujoco_sim.hpp"
#include "policy_registry.hpp"
#include "recording.hpp"
#include "wbc_fsm.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>

namespace g1::wholebody {
namespace {
constexpr const char* kLoco = "LOCO_V2";
constexpr const char* kTrack = "MOTION_TRACK";
constexpr int kWindowSteps = kPhysicsHz / 2;

struct Event {
  enum class Type { Velocity, Motion, Loco, Stop };
  int tick;
  Type type;
  std::array<double, 3> velocity{};
  std::string clip;
};

struct Options {
  std::string model, loco_policy, loco_config, motion_policy, motion_config, script, record, json;
  std::map<std::string, std::string> motions;
  double duration = 12.0;
  double inference_ms = 20.0;
  double entry_max_joint_error = 1.0;
  int blend_steps = kBlendSteps;
  int phase_match_window = 0;
  bool entry_gate = false;
};

double number(const std::string& text) {
  std::size_t parsed = 0;
  const double value = std::stod(text, &parsed);
  if (parsed != text.size() || !std::isfinite(value)) throw std::invalid_argument("invalid number: " + text);
  return value;
}

int nonnegativeInt(const std::string& text) {
  int value = 0;
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value < 0)
    throw std::invalid_argument("expected a nonnegative integer: " + text);
  return value;
}

int controlTick(double seconds) {
  const double ticks = seconds * kPolicyHz;
  if (ticks < 0 || ticks > std::numeric_limits<int>::max() / kDecimation ||
      std::abs(ticks - std::round(ticks)) > 1e-8)
    throw std::invalid_argument("scenario times and duration must be multiples of 0.02 s");
  return static_cast<int>(std::round(ticks));
}

std::vector<Event> parseEvents(const Options& options, int duration) {
  std::istringstream script(options.script);
  std::vector<Event> events;
  for (std::string row; std::getline(script, row, ';');) {
    const auto colon = row.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("expected TIME:EVENT in --cmd-script");
    const int tick = controlTick(number(row.substr(0, colon)));
    if (tick >= duration || (!events.empty() && tick <= events.back().tick))
      throw std::invalid_argument("script ticks must be increasing and before duration");
    const auto body = row.substr(colon + 1);
    if (body == "loco") events.push_back({tick, Event::Type::Loco, {}, {}});
    else if (body == "estop") events.push_back({tick, Event::Type::Stop, {}, {}});
    else if (body.rfind("motion=", 0) == 0) {
      const auto name = body.substr(7);
      if (!options.motions.count(name)) throw std::invalid_argument("unknown scripted motion: " + name);
      events.push_back({tick, Event::Type::Motion, {}, name});
    } else {
      Event event{tick, Event::Type::Velocity, {}, {}};
      std::istringstream values(body);
      for (auto& axis : event.velocity) {
        std::string value;
        if (!std::getline(values, value, ',')) throw std::invalid_argument("expected VX,VY,WZ");
        axis = number(value);
      }
      if (!values.eof()) throw std::invalid_argument("expected exactly three velocity components");
      events.push_back(std::move(event));
    }
  }
  if (!options.script.empty() && options.script.back() == ';') throw std::invalid_argument("empty script event");
  return events;
}

void usage() {
  std::cout << "g1_wbc_sim --model SCENE.xml --loco-policy LOCO.onnx --loco-config LOCO.yaml\n"
               "           --motion-policy TRACK.onnx --motion-config TRACK.yaml --motion ID=CLIP.g1m ...\n"
               "           [--headless | --record OUT.mp4] [--duration SEC] [--blend-steps 120]\n"
               "           [--cmd-script '0:0.3,0,0;2:0,0,0;3:motion=squat_stand;9:0.3,0,0']\n"
               "           [--phase-match-window K] [--entry-gate] [--entry-max-joint-err 1.0]\n"
               "           [--inference-timeout-ms 20] [--json-out REPORT.json]\n"
               "Script events support VX,VY,WZ, motion=ID, loco and estop on 20 ms ticks.\n";
}

Options parseOptions(int argc, char** argv) {
  Options options;
  bool mode = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&] {
      if (++i >= argc) throw std::invalid_argument("missing value for " + arg);
      return std::string(argv[i]);
    };
    if (arg == "--model") options.model = value();
    else if (arg == "--loco-policy") options.loco_policy = value();
    else if (arg == "--loco-config") options.loco_config = value();
    else if (arg == "--motion-policy") options.motion_policy = value();
    else if (arg == "--motion-config") options.motion_config = value();
    else if (arg == "--duration") options.duration = number(value());
    else if (arg == "--inference-timeout-ms") options.inference_ms = number(value());
    else if (arg == "--blend-steps") options.blend_steps = nonnegativeInt(value());
    else if (arg == "--phase-match-window") options.phase_match_window = nonnegativeInt(value());
    else if (arg == "--entry-gate") options.entry_gate = true;
    else if (arg == "--entry-max-joint-err") options.entry_max_joint_error = number(value());
    else if (arg == "--cmd-script") options.script = value();
    else if (arg == "--json-out") options.json = value();
    else if (arg == "--motion") {
      const auto entry = value();
      const auto eq = entry.find('=');
      if (eq == 0 || eq == std::string::npos || eq + 1 == entry.size() ||
          !options.motions.emplace(entry.substr(0, eq), entry.substr(eq + 1)).second)
        throw std::invalid_argument("--motion requires a unique ID=PATH");
    } else if (arg == "--headless" || arg == "--record") {
      if (mode) throw std::invalid_argument("choose one of --headless or --record");
      mode = true;
      if (arg == "--record") {
        options.record = value();
        if (options.record.empty()) throw std::invalid_argument("--record requires an output path");
      }
    } else throw std::invalid_argument("unknown option: " + arg);
  }
  if (options.model.empty() || options.loco_policy.empty() || options.loco_config.empty() ||
      options.motion_policy.empty() || options.motion_config.empty() || options.motions.empty())
    throw std::invalid_argument("scene, both ONNX/YAML pairs and at least one --motion are required");
  if (controlTick(options.duration) < 1 || options.inference_ms <= 0)
    throw std::invalid_argument("duration and inference timeout must be positive");
  if (options.entry_max_joint_error <= 0.0)
    throw std::invalid_argument("--entry-max-joint-err must be positive");
  return options;
}

struct Sample {
  double rate = 0.0, utilization = 0.0;
  std::size_t saturated = 0, clipped = 0, synchronized = 0;
};

struct Transition {
  std::size_t step;
  WbcState from, to;
  std::string clip, reason;
};

struct EntryAttempt {
  double sim_time;
  std::string clip;
  MotionEntryDiagnostics diagnostics;
  MotionAdmission admission;
};

void jsonString(std::ostream& out, const std::string& value) {
  constexpr char hex[] = "0123456789abcdef";
  out << '"';
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
    else if (c < 32) out << "\\u00" << hex[c >> 4] << hex[c & 15];
    else out << static_cast<char>(c);
  }
  out << '"';
}

void writeInference(std::ostream& out, std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const auto index = samples.empty() ? 0 : (99 * samples.size() + 99) / 100 - 1;
  out << "{\"samples\":" << samples.size()
      << ",\"mean_us\":" << (samples.empty() ? 0.0 : std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size())
      << ",\"p99_us\":" << (samples.empty() ? 0.0 : samples[index])
      << ",\"max_us\":" << (samples.empty() ? 0.0 : samples.back()) << '}';
}

void writeOptionalNumber(std::ostream& out, std::optional<double> value) {
  if (value) out << *value;
  else out << "null";
}

const char* entryRejectionReason(MotionAdmission admission) {
  if (admission == MotionAdmission::JointErrorExceeded) return "entry_max_joint_err_exceeded";
  if (admission == MotionAdmission::Busy) return "motion_requested_while_busy";
  return nullptr;
}

class Runtime {
 public:
  explicit Runtime(const Options& options)
      : options_(options), fsm_(options.blend_steps),
        scene_(DeployConfig::load(options.loco_config), options.model) {
    registry_.add(kLoco, options.loco_policy, options.loco_config);
    registry_.addMotion(kTrack, options.motion_policy, options.motion_config);
    loco_ = &dynamic_cast<LocoV2Slot&>(registry_.slot(kLoco));
    motion_ = &dynamic_cast<MotionTrackSlot&>(registry_.slot(kTrack));
    for (const auto& [id, path] : options.motions) motion_->addClip(id, MotionClip::load(path));
    for (const auto* slot : {static_cast<PolicySlot*>(loco_), static_cast<PolicySlot*>(motion_)}) {
      if (!slot->config().velocity_limit)
        throw std::invalid_argument("both WBC slots require velocity_limit and saturation_effort");
    }
    for (std::size_t s = 0; s < kJoints; ++s) {
      const auto& sdk = sdkJointNames();
      const auto j = std::find(sdk.begin(), sdk.end(), loco_->config().joint_names[s]);
      bindings_[j - sdk.begin()] = scene_.bindings()[s];
    }
    applied_ = desired_ = loco_->nominal();
    source_motors_ = motors_ = loco_->motors();
    std::cout << "WBC preloaded 2 policies and " << options.motions.size()
              << " clips; blend_steps=" << options.blend_steps << '\n';
  }

  int run() {
    const int frames = controlTick(options_.duration);
    const auto events = parseEvents(options_, frames);
    std::size_t next = 0;
    const auto advance = [&](int frame) -> std::optional<RecordingFrame> {
      if (invalid_physics_) return std::nullopt;
      if (next < events.size() && events[next].tick == frame) handle(events[next++]);
      for (int step = 0; step < kDecimation && !invalid_physics_; ++step) {
        stepPhysics(step == 0);
        if (fsm_.state() == WbcState::E_STOP && options_.record.empty()) break;
      }
      std::ostringstream hud;
      hud << stateName(fsm_.state()) << "  |  blend " << std::fixed << std::setprecision(1)
          << 100.0 * fsm_.progress() << "%  |  sim_time " << std::setprecision(2) << scene_.data()->time << " s";
      if (fsm_.state() == WbcState::MOTION_TRACK) hud << "\n" << current_clip_ << "  frame " << displayed_frame_;
      else if (fsm_.settling()) hud << "\nZero-velocity settle";
      return RecordingFrame{hud.str()};
    };
    if (options_.record.empty()) {
      for (int frame = 0; frame < frames && fsm_.state() != WbcState::E_STOP; ++frame) advance(frame);
    } else {
      recordOffscreen(scene_, options_.record, frames, advance);
    }
    if (fsm_.state() == WbcState::MOTION_TRACK) {
      stop("motion_timeout");
      writeDamping();
    }
    writeReport();
    return fsm_.state() == WbcState::E_STOP ? 2 : 0;
  }

 private:
  bool finiteState() {
    const auto* d = scene_.data();
    return std::all_of(d->qpos, d->qpos + scene_.model()->nq, [](double x) { return std::isfinite(x); }) &&
        std::all_of(d->qvel, d->qvel + scene_.model()->nv, [](double x) { return std::isfinite(x); });
  }

  RobotObservation observation() {
    RobotObservation obs;
    const auto* data = scene_.data();
    for (std::size_t i = 0; i < kJoints; ++i) {
      obs.q[i] = data->qpos[bindings_[i].qpos_adr];
      obs.qdot[i] = data->qvel[bindings_[i].dof_adr];
    }
    const auto* q = data->qpos + scene_.freeQposAdr() + 3;
    obs.pelvis = Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized();
    obs.angular = scene_.bodyAngularVelocity();
    obs.gravity = scene_.projectedGravity();
    obs.velocity_command = fsm_.velocity();
    return obs;
  }

  void recordTransition(WbcState from, const std::string& reason) {
    source_motors_ = motors_;
    switches_.push_back({samples_.size(), from, fsm_.state(), current_clip_, reason});
    entry_sync_ = true;
    std::cout << stateName(from) << " -> " << stateName(fsm_.state()) << " at "
              << scene_.data()->time << " s (" << reason << ", " << current_clip_ << ")\n";
  }

  void handle(const Event& event) {
    if (fsm_.state() == WbcState::E_STOP) return;
    switch (event.type) {
      case Event::Type::Velocity: {
        auto command = event.velocity;
        for (std::size_t i = 0; i < command.size(); ++i)
          command[i] = loco_->config().command_ranges[i].apply(command[i]);
        fsm_.setVelocity(command);
        break;
      }
      case Event::Type::Motion:
        requestMotion(event.clip);
        break;
      case Event::Type::Loco:
        returnToLoco("return_requested");
        break;
      case Event::Type::Stop:
        stop("scripted_e_stop");
        break;
    }
  }

  void requestMotion(const std::string& clip) {
    if (!finiteState()) {
      stop("nonfinite_state");
      return;
    }
    const auto obs = observation();
    const auto diagnostics = motion_->diagnoseEntry(clip, obs.q, obs.qdot, options_.phase_match_window);
    const std::optional<double> limit = options_.entry_gate ? std::optional(options_.entry_max_joint_error)
                                                            : std::nullopt;
    const auto admission = fsm_.requestMotion(applied_, diagnostics.joint_max_rad, limit);
    entries_.push_back({scene_.data()->time, clip, diagnostics, admission});

    if (admission == MotionAdmission::Accepted) {
      current_clip_ = clip;
      motion_->begin(clip, obs.pelvis, diagnostics.start_frame);
      recordTransition(WbcState::LOCO_V2, "motion_requested");
    } else if (admission == MotionAdmission::JointErrorExceeded) {
      std::cout << "MOTION_TRACK rejected at " << scene_.data()->time << " s (" << clip
                << ", joint error " << diagnostics.joint_max_rad << " rad > " << *limit << " rad)\n";
    } else {
      stop(entryRejectionReason(admission));
    }
  }

  void returnToLoco(const std::string& reason) {
    const bool automatic = reason == "motion_completed";
    if (!fsm_.requestLoco(applied_, automatic)) return;
    if (automatic) ++completed_motions_;
    motion_->stop();
    recordTransition(WbcState::MOTION_TRACK, reason);
  }

  void stop(const std::string& reason) {
    if (fsm_.state() == WbcState::E_STOP) return;
    fsm_.stop(reason);
    stop_step_ = samples_.size();
    std::cout << "E_STOP at " << scene_.data()->time << " s (" << reason << ")\n";
  }

  void writeDamping() {
    for (std::size_t i = 0; i < kJoints; ++i) {
      const auto& binding = bindings_[i];
      const double velocity = scene_.data()->qvel[binding.dof_adr];
      scene_.data()->ctrl[binding.act_id] = std::isfinite(velocity)
          ? clipMotorTorque(-applied_.kd[i] * velocity, velocity, binding.torque_limit,
                            motors_.saturation[i], motors_.velocity[i]).applied
          : 0.0;
    }
  }

  void controlStep(Sample& sample) {
    if (fsm_.state() == WbcState::MOTION_TRACK && motion_->finished()) returnToLoco("motion_completed");
    if (fsm_.settling()) {
      const auto velocity = scene_.bodyLinearVelocity();
      fsm_.observeSteady(velocity.head<2>().norm() < 0.18 && std::abs(scene_.bodyAngularVelocity().z()) < 0.25);
    }
    const bool tracking = fsm_.state() == WbcState::MOTION_TRACK;
    PolicySlot& active = tracking ? static_cast<PolicySlot&>(*motion_) : static_cast<PolicySlot&>(*loco_);
    try {
      const auto obs = observation();
      if (entry_sync_) {
        sample.clipped += active.syncAction(applied_.target).clipped_joints;
        sample.synchronized += kJoints;
        entry_sync_ = false;
      }
      sample.clipped += registry_.synchronizeInactive(tracking ? kTrack : kLoco, obs, applied_.target);
      sample.synchronized += kJoints * (registry_.size() - 1);
      const auto result = active.infer(active.observe(obs));
      const double elapsed = active.lastInferenceUs();
      (tracking ? track_us_ : loco_us_).push_back(elapsed);
      if (elapsed > options_.inference_ms * 1000.0) {
        stop("inference_timeout");
        return;
      }
      desired_ = result.physical_command;
      if (tracking) {
        displayed_frame_ = motion_->frame();
        motion_->advance();
      }
    } catch (const std::exception& error) {
      std::cerr << "Policy evaluation failed: " << error.what() << '\n';
      stop("policy_error");
    }
  }

  void stepPhysics(bool policy_tick) {
    if (!finiteState()) {
      stop("nonfinite_state");
      writeDamping();
      invalid_physics_ = true;
      return;
    }
    if (scene_.fallen()) stop("fall_detected");
    Sample sample;
    if (policy_tick && fsm_.state() != WbcState::E_STOP) controlStep(sample);
    if (fsm_.state() == WbcState::E_STOP) {
      applied_.kp.fill(0.0);
    } else {
      applied_ = fsm_.command(desired_);
      const auto& target = fsm_.state() == WbcState::LOCO_V2 ? loco_->motors() : motion_->motors();
      const double weight = fsm_.progress();
      for (std::size_t i = 0; i < kJoints; ++i) {
        motors_.velocity[i] = (1.0 - weight) * source_motors_.velocity[i] + weight * target.velocity[i];
        motors_.saturation[i] = (1.0 - weight) * source_motors_.saturation[i] + weight * target.saturation[i];
      }
    }
    auto* data = scene_.data();
    double rate_squared = 0.0;
    for (std::size_t i = 0; i < kJoints; ++i) {
      const auto& bind = bindings_[i];
      const double velocity = data->qvel[bind.dof_adr];
      const double raw = applied_.kp[i] * (applied_.target[i] - data->qpos[bind.qpos_adr]) - applied_.kd[i] * velocity;
      const auto torque = clipMotorTorque(raw, velocity, bind.torque_limit, motors_.saturation[i], motors_.velocity[i]);
      data->ctrl[bind.act_id] = torque.applied;
      if (!samples_.empty()) {
        const double rate = (torque.applied - previous_torque_[i]) / kPhysicsDt;
        rate_squared += rate * rate;
      }
      previous_torque_[i] = torque.applied;
      sample.utilization = std::max(sample.utilization, std::abs(torque.applied) / bind.torque_limit);
      sample.saturated += torque.saturated;
    }
    sample.rate = std::sqrt(rate_squared / kJoints);

    const double expected = data->time + kPhysicsDt;
    mj_step(scene_.model(), data);
    samples_.push_back(sample);
    if (std::abs(data->time - expected) > 1e-10 || !finiteState()) {
      stop("invalid_physics_step");
      writeDamping();
      invalid_physics_ = true;
      return;
    }
    mj_forward(scene_.model(), data);
    fsm_.advance();
    if (scene_.fallen()) {
      stop("fall_detected");
      writeDamping();
    } else if (const auto vx = fsm_.postReturnVx()) {
      post_return_.sample(scene_.bodyLinearVelocity().x(), *vx);
    }
  }

  void writeEntries(std::ostream& out) const {
    const bool rejected = std::any_of(entries_.begin(), entries_.end(), [](const EntryAttempt& entry) {
      return entry.admission != MotionAdmission::Accepted;
    });
    out << ",\n  \"entry_rejected\":" << (rejected ? "true" : "false") << ",\n  \"entry_diagnostics\":[";
    for (std::size_t i = 0; i < entries_.size(); ++i) {
      const auto& entry = entries_[i];
      const auto& diagnostics = entry.diagnostics;
      const auto* reason = entryRejectionReason(entry.admission);
      out << (i ? ",\n    {" : "\n    {") << "\"sim_time_s\":" << entry.sim_time << ",\"clip_id\":";
      jsonString(out, entry.clip);
      out << ",\"start_frame\":" << diagnostics.start_frame
          << ",\"entry_joint_max_rad\":" << diagnostics.joint_max_rad
          << ",\"entry_joint_l2_rad\":" << diagnostics.joint_l2_rad
          << ",\"entry_qdot_l2_rads\":" << diagnostics.qdot_l2_rads
          << ",\"entry_rejected\":" << (reason ? "true" : "false");
      if (reason) {
        out << ",\"entry_rejection_reason\":";
        jsonString(out, reason);
      }
      out << '}';
    }
    out << ']';
  }

  void writeReport() {
    const bool survived = fsm_.state() != WbcState::E_STOP;
    const auto reason = survived ? "duration_reached" : fsm_.stopReason();
    const double elapsed = samples_.size() * kPhysicsDt;
    std::cout << "WBC: " << reason << " at " << elapsed << " / " << options_.duration
              << " s, " << completed_motions_ << " completed motions, " << switches_.size() << " transitions\n";
    if (options_.json.empty()) return;
    std::ofstream out(options_.json);
    if (!out) throw std::runtime_error("cannot write WBC JSON: " + options_.json);
    out << std::setprecision(12)
        << "{\n  \"survived\":" << (survived ? "true" : "false")
        << ",\n  \"survived_s\":" << stop_step_.value_or(samples_.size()) * kPhysicsDt
        << ",\n  \"elapsed_s\":" << elapsed << ",\n  \"requested_duration_s\":" << options_.duration
        << ",\n  \"blend_steps\":" << options_.blend_steps << ",\n  \"completed_motions\":" << completed_motions_
        << ",\n  \"final_state\":";
    jsonString(out, stateName(fsm_.state()));
    out << ",\n  \"termination_reason\":";
    jsonString(out, reason);
    out << ",\n  \"phase_match_window\":" << options_.phase_match_window
        << ",\n  \"entry_gate\":" << (options_.entry_gate ? "true" : "false")
        << ",\n  \"entry_max_joint_err_rad\":" << options_.entry_max_joint_error;
    writeEntries(out);
    out << ",\n  \"post_return_metrics\":{\"post_return_walk_s\":" << post_return_.walkSeconds()
        << ",\"post_return_mean_vx_mps\":";
    writeOptionalNumber(out, post_return_.meanVx());
    out << ",\"post_return_vx_rmse_mps\":";
    writeOptionalNumber(out, post_return_.vxRmse());
    out << '}';
    out << ",\n  \"inputs\":{\"scene\":";
    jsonString(out, options_.model);
    out << ",\"loco_policy\":";
    jsonString(out, options_.loco_policy);
    out << ",\"loco_config\":";
    jsonString(out, options_.loco_config);
    out << ",\"motion_policy\":";
    jsonString(out, options_.motion_policy);
    out << ",\"motion_config\":";
    jsonString(out, options_.motion_config);
    out << ",\"command_script\":";
    jsonString(out, options_.script);
    out << ",\"motions\":{";
    bool first_motion = true;
    for (const auto& [name, path] : options_.motions) {
      if (!first_motion) out << ',';
      jsonString(out, name);
      out << ':';
      jsonString(out, path);
      first_motion = false;
    }
    out << "}}";
    out << ",\n  \"inference\":{\"LOCO_V2\":";
    writeInference(out, loco_us_);
    out << ",\"MOTION_TRACK\":";
    writeInference(out, track_us_);
    out << "},\n  \"transitions\":[";
    for (std::size_t i = 0; i < switches_.size(); ++i) {
      const auto& event = switches_[i];
      const auto first = event.step > kWindowSteps ? event.step - kWindowSteps : 0;
      const auto end = std::min(event.step + kWindowSteps + 1, samples_.size());
      double peak_rate = 0.0, peak_util = 0.0;
      std::size_t saturated = 0, peak_sat = 0, clipped = 0, synchronized = 0;
      for (auto j = first; j < end; ++j) {
        const auto& s = samples_[j];
        peak_rate = std::max(peak_rate, s.rate);
        peak_util = std::max(peak_util, s.utilization);
        peak_sat = std::max(peak_sat, s.saturated);
        saturated += s.saturated;
        clipped += s.clipped;
        synchronized += s.synchronized;
      }
      out << (i ? ",\n    {" : "\n    {") << "\"sim_time_s\":" << event.step * kPhysicsDt << ",\"from\":";
      jsonString(out, stateName(event.from));
      out << ",\"to\":";
      jsonString(out, stateName(event.to));
      out << ",\"clip_id\":";
      jsonString(out, event.clip);
      out << ",\"reason\":";
      jsonString(out, event.reason);
      out << ",\"window_samples\":" << end - first
          << ",\"peak_torque_rate_rms_nms\":" << peak_rate
          << ",\"peak_torque_util\":" << peak_util
          << ",\"peak_torque_sat_ratio\":" << double(peak_sat) / kJoints
          << ",\"torque_sat_ratio\":" << double(saturated) / std::max<std::size_t>(1, (end - first) * kJoints)
          << ",\"equivalent_last_action_clip_ratio\":" << double(clipped) / std::max<std::size_t>(1, synchronized)
          << ",\"equivalent_last_action_clipped\":" << clipped << ",\"equivalent_last_action_samples\":" << synchronized << '}';
    }
    out << "\n  ]\n}\n";
    out.close();
    if (!out) throw std::runtime_error("failed to write WBC JSON: " + options_.json);
  }

  const Options& options_;
  WbcFsm fsm_;
  MujocoSim scene_;
  PolicyRegistry registry_;
  LocoV2Slot* loco_ = nullptr;
  MotionTrackSlot* motion_ = nullptr;
  std::array<JointBinding, kJoints> bindings_{};
  PositionCommand applied_, desired_;
  MotorLimits source_motors_, motors_;
  JointVector previous_torque_{};
  std::vector<Sample> samples_;
  std::vector<Transition> switches_;
  std::vector<EntryAttempt> entries_;
  PostReturnMetrics post_return_;
  std::vector<double> loco_us_, track_us_;
  std::string current_clip_;
  std::size_t displayed_frame_ = 0, completed_motions_ = 0;
  std::optional<std::size_t> stop_step_;
  bool entry_sync_ = false, invalid_physics_ = false;
};
}  // namespace
}  // namespace g1::wholebody

int main(int argc, char** argv) {
  using namespace g1::wholebody;
  try {
    if (argc == 1 || (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))) {
      usage();
      return argc == 1 ? 1 : 0;
    }
    const auto options = parseOptions(argc, argv);
    return Runtime(options).run();
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
