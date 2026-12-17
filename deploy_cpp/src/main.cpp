#include "mujoco_sim.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
void usage() {
  std::cout << "Usage: g1_sim2sim --model MODEL.xml --policy POLICY.onnx --config deploy.yaml\n"
            << "                   [--headless | --gui | --record OUT.mp4] [--duration SECONDS]\n"
            << "                   [--cmd VX VY WZ] [--cmd-script '0:0.5,0,0;3:estop']\n"
            << "                   [--ignore-command-limits (headless only)]\n"
            << "                   [--standup-mode harness|direct] [--debug-ticks N]\n"
            << "                   [--payload-mass KG] [--friction MU] [--kp-scale F] [--kd-scale F]\n"
            << "                   [--payload-body NAME] [--com-offset X Y Z]\n"
            << "                   [--action-delay-ms MS] [--push-force N | --push-dv M/S] [--push-interval S]\n"
            << "                   [--push-duration S] [--json-out PATH]\n"
            << "Headless defaults to direct (RL_WALK at t=0) and an 8 s walk.\n"
            << "GUI defaults to harness (1 s STAND_UP, then wait for Enter) and unlimited duration.\n"
            << "Debug ticks print the first N policy calls (default 0).\n"
            << "Record uses a hidden GLFW context at 720p/50 fps. Duration is total simulated time.\n"
            << "Record scripts use absolute simulation times in 20 ms increments.\n"
            << "Periodic pushes are available in headless and record modes.\n"
            << "Exit codes: 0=completed, 1=error, 2=E_STOP/fall. Paths are relative to cwd.\n";
}
double number(const std::string& text) {
  std::size_t used = 0;
  const double value = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument("invalid number: " + text);
  return value;
}
std::size_t ticks(const std::string& count, const std::string& flag) {
  std::size_t value = 0;
  const auto end = count.data() + count.size();
  const auto parsed = std::from_chars(count.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end)
    throw std::invalid_argument(flag + " must be a nonnegative integer");
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model, policy, config, recording, command_script;
    bool gui = false, mode_set = false, duration_set = false, ignore_command_limits = false;
    double duration = 8.0;
    std::optional<g1::StandupMode> standup_mode;
    std::size_t debug_ticks = 0;
    g1::StressOptions stress;
    std::array<double, 3> command{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto next = [&]() -> std::string {
        if (++i >= argc) throw std::invalid_argument("missing argument after " + arg);
        return argv[i];
      };
      if (arg == "--help" || arg == "-h") { usage(); return 0; }
      if (arg == "--model") model = next();
      else if (arg == "--policy") policy = next();
      else if (arg == "--config") config = next();
      else if (arg == "--duration") {
        duration = number(next());
        duration_set = true;
        if (duration <= 0.0) throw std::invalid_argument("duration must be positive");
      } else if (arg == "--cmd") {
        for (double& value : command) value = number(next());
      } else if (arg == "--ignore-command-limits") {
        ignore_command_limits = true;
      } else if (arg == "--cmd-script") {
        command_script = next();
        if (command_script.empty()) throw std::invalid_argument("--cmd-script must be nonempty");
      } else if (arg == "--standup-mode") {
        const auto mode = next();
        if (mode == "harness") standup_mode = g1::StandupMode::Harness;
        else if (mode == "direct") standup_mode = g1::StandupMode::Direct;
        else throw std::invalid_argument("--standup-mode must be harness or direct");
      } else if (arg == "--debug-ticks") {
        debug_ticks = ticks(next(), arg);
      } else if (arg == "--payload-mass") {
        stress.payload_mass = number(next());
      } else if (arg == "--payload-body") {
        stress.payload_body = next();
      } else if (arg == "--com-offset") {
        for (auto& axis : stress.com_offset) axis = number(next());
      } else if (arg == "--friction") {
        stress.friction = number(next());
      } else if (arg == "--kp-scale") {
        stress.kp_scale = number(next());
      } else if (arg == "--kd-scale") {
        stress.kd_scale = number(next());
      } else if (arg == "--action-delay-ms") {
        stress.action_delay_ms = number(next());
      } else if (arg == "--push-force") {
        stress.push_force = number(next());
      } else if (arg == "--push-dv") {
        stress.push_dv = number(next());
      } else if (arg == "--push-interval") {
        stress.push_interval = number(next());
      } else if (arg == "--push-duration") {
        stress.push_duration = number(next());
      } else if (arg == "--json-out") {
        stress.json_out = next();
        if (stress.json_out.empty()) throw std::invalid_argument("--json-out must be a nonempty path");
      } else if (arg == "--gui" || arg == "--headless" || arg == "--record") {
        if (mode_set) throw std::invalid_argument("choose one of --gui, --headless or --record");
        mode_set = true;
        gui = arg == "--gui";
        if (arg == "--record") {
          recording = next();
          if (recording.empty()) throw std::invalid_argument("--record must be a nonempty path");
        }
      } else throw std::invalid_argument("unknown argument: " + arg);
    }
    if (model.empty() || policy.empty() || config.empty()) {
      usage();
      throw std::invalid_argument("--model, --policy and --config are required");
    }
    if (gui && (stress.push_force != 0.0 || stress.push_dv != 0.0))
      throw std::invalid_argument("periodic pushes require --headless or --record");
    if (recording.empty() && !command_script.empty())
      throw std::invalid_argument("--cmd-script requires --record");
    if (ignore_command_limits && (gui || !recording.empty()))
      throw std::invalid_argument("--ignore-command-limits requires headless mode");
    const auto mode = standup_mode.value_or(gui ? g1::StandupMode::Harness : g1::StandupMode::Direct);
    g1::MujocoSim sim(g1::DeployConfig::load(config), model, policy, mode, debug_ticks, stress);
    sim.setCommand(command, !ignore_command_limits);
    if (sim.command() != command) std::cout << "Command clipped to configured base_velocity ranges\n";
    if (!recording.empty()) return sim.runRecording(duration, recording, command_script);
    return gui ? sim.runGui(duration_set ? duration : 0.0) : sim.runHeadless(duration);
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
