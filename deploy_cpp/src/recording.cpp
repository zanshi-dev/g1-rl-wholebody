#include "mujoco_sim.hpp"
#include "recording.hpp"

#include <GLFW/glfw3.h>

#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace g1 {
namespace {
constexpr int kWidth = 1280;
constexpr int kHeight = 720;
constexpr int kFps = 50;
constexpr int kStepsPerFrame = 10;
static_assert(kStepsPerFrame * kPhysicsDt == 1.0 / kFps);

struct CommandEvent {
  int frame;
  std::optional<std::array<double, 3>> command;
};

double parseNumber(const std::string& value) {
  std::size_t parsed = 0;
  const double number = std::stod(value, &parsed);
  if (!std::isfinite(number) || parsed != value.size())
    throw std::invalid_argument("invalid script number: " + value);
  return number;
}

int frameIndex(double seconds) {
  const double frames = seconds * kFps;
  if (!std::isfinite(frames) || frames < 0 || frames > std::numeric_limits<int>::max() ||
      std::abs(frames - std::round(frames)) > 1e-8)
    throw std::invalid_argument("recording times must be nonnegative multiples of 0.02 s");
  return static_cast<int>(std::round(frames));
}

std::vector<CommandEvent> parseScript(const std::string& script, int frame_count) {
  std::vector<CommandEvent> events;
  if (!script.empty() && script.back() == ';') throw std::invalid_argument("empty script event");
  std::istringstream input(script);
  for (std::string entry; std::getline(input, entry, ';');) {
    const auto colon = entry.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("expected TIME:VX,VY,WZ or TIME:estop");
    const int frame = frameIndex(parseNumber(entry.substr(0, colon)));
    if (frame >= frame_count || (!events.empty() && frame <= events.back().frame))
      throw std::invalid_argument("script times must be increasing and inside the recording");
    if (!events.empty() && !events.back().command)
      throw std::invalid_argument("estop must be the last script event");
    const auto command = entry.substr(colon + 1);
    if (command == "estop") {
      events.push_back({frame, std::nullopt});
      continue;
    }
    const auto first = command.find(',');
    const auto second = first == std::string::npos ? first : command.find(',', first + 1);
    if (second == std::string::npos) throw std::invalid_argument("expected three script velocity components");
    events.push_back({frame, std::array<double, 3>{
        parseNumber(command.substr(0, first)), parseNumber(command.substr(first + 1, second - first - 1)),
        parseNumber(command.substr(second + 1))}});
  }
  return events;
}

std::string shellQuote(const std::string& value) {
  std::string quoted = "'";
  for (const char c : value) {
    if (c == '\'') quoted += "'\\''";
    else quoted += c;
  }
  return quoted + "'";
}

class Encoder {
 public:
  Encoder() : previous_(std::signal(SIGPIPE, SIG_IGN)) {
    if (previous_ == SIG_ERR) throw std::runtime_error("cannot set SIGPIPE handler for ffmpeg");
  }
  ~Encoder() {
    if (pipe_) pclose(pipe_);
    std::signal(SIGPIPE, previous_);
  }

  void open(const std::string& output) {
    const std::string command = "ffmpeg -nostdin -hide_banner -loglevel error -y "
        "-f rawvideo -pix_fmt rgb24 -s 1280x720 -r 50 -i - -vf vflip "
        "-c:v libx264 -preset veryfast -threads 2 -pix_fmt yuv420p -crf 18 -movflags +faststart -f mp4 " +
        shellQuote(std::filesystem::absolute(output).string());
    pipe_ = popen(command.c_str(), "w");
    if (!pipe_) throw std::runtime_error("cannot start ffmpeg");
  }

  void write(const std::vector<unsigned char>& pixels) {
    // 阻塞写入保证编码器收到每一帧，吞吐只改变生成时间。
    if (std::fwrite(pixels.data(), 1, pixels.size(), pipe_) != pixels.size())
      throw std::runtime_error("cannot write frame to ffmpeg");
  }

  void finish() {
    if (pclose(std::exchange(pipe_, nullptr)) != 0)
      throw std::runtime_error("ffmpeg failed to finalize the recording");
  }

 private:
  void (*previous_)(int);
  std::FILE* pipe_ = nullptr;
};

class OffscreenRenderer {
 public:
  OffscreenRenderer() : pixels_(3 * kWidth * kHeight) {
    mjv_defaultCamera(&camera_);
    mjv_defaultOption(&option_);
    mjv_defaultScene(&scene_);
    mjr_defaultContext(&context_);
  }
  ~OffscreenRenderer() {
    // MuJoCo 的 GPU 资源必须先于承载它的 GLFW 上下文释放。
    mjr_freeContext(&context_);
    mjv_freeScene(&scene_);
    if (window_) glfwDestroyWindow(window_);
    if (initialized_) glfwTerminate();
  }

  void initialize(MujocoSim& sim) {
    glfwSetErrorCallback([](int, const char* message) { std::cerr << "GLFW: " << message << '\n'; });
    if (!glfwInit()) throw std::runtime_error("recording needs a GLFW display (WSLg, X11 or Xvfb)");
    initialized_ = true;
    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    window_ = glfwCreateWindow(64, 64, "G1 Offscreen", nullptr, nullptr);
    if (!window_) throw std::runtime_error("cannot create hidden OpenGL context");
    glfwMakeContextCurrent(window_);
    // 在创建 mjrContext 前确定离屏缓冲尺寸，避免使用隐藏窗口的帧缓冲。
    sim.model()->vis.global.offwidth = kWidth;
    sim.model()->vis.global.offheight = kHeight;
    sim.model()->vis.quality.offsamples = 0;
    mjv_makeScene(sim.model(), &scene_, 2000);
    // 离屏画面关闭会在粗糙地形产生条纹的阴影，物理接触不变。
    scene_.flags[mjRND_SHADOW] = 0;
    scene_.flags[mjRND_REFLECTION] = 0;
    mjr_makeContext(sim.model(), &context_, mjFONTSCALE_150);

    camera_.azimuth = 115;
    camera_.elevation = -17;
    camera_.distance = 3.05;
    const auto* pelvis = sim.data()->xpos + 3 * sim.pelvisBodyId();
    camera_.lookat[0] = pelvis[0] + .24;
    camera_.lookat[1] = pelvis[1];
    camera_.lookat[2] = pelvis[2] - .25;
  }

  const std::vector<unsigned char>& render(MujocoSim& sim, const RecordingFrame& frame) {
    const auto* pelvis = sim.data()->xpos + 3 * sim.pelvisBodyId();
    const std::array<double, 3> target = {pelvis[0] + .24, pelvis[1], pelvis[2] - .25};
    // 固定视角和每帧滤波系数，跟踪相机只依赖仿真序列。
    for (std::size_t axis = 0; axis < target.size(); ++axis)
      camera_.lookat[axis] += .16 * (target[axis] - camera_.lookat[axis]);
    mjv_updateScene(sim.model(), sim.data(), &option_, nullptr, &camera_, mjCAT_ALL, &scene_);
    mjr_setBuffer(mjFB_OFFSCREEN, &context_);
    if (context_.currentBuffer != mjFB_OFFSCREEN) throw std::runtime_error("MuJoCo offscreen buffer unavailable");
    mjr_render(viewport_, &scene_, &context_);
    mjr_overlay(mjFONT_SHADOW, mjGRID_TOPLEFT, viewport_, frame.hud.c_str(), nullptr, &context_);
    if (frame.push) {
      const mjrRect push_view{0, 0, kWidth, kHeight - 62};
      mjr_rectangle({kWidth - 235, push_view.height - 49, 230, 44}, .76f, .20f, .09f, 1.f);
      mjr_overlay(mjFONT_BIG, mjGRID_TOPRIGHT, push_view, "PUSH ACTIVE", nullptr, &context_);
    }
    // OpenGL 按底行优先读回，ffmpeg 的 vflip 在编码前恢复正常方向。
    mjr_readPixels(pixels_.data(), nullptr, viewport_, &context_);
    return pixels_;
  }

 private:
  mjvCamera camera_{};
  mjvOption option_{};
  mjvScene scene_{};
  mjrContext context_{};
  const mjrRect viewport_{0, 0, kWidth, kHeight};
  GLFWwindow* window_ = nullptr;
  bool initialized_ = false;
  std::vector<unsigned char> pixels_;
};
}  // namespace

void recordOffscreen(MujocoSim& sim, const std::string& output, int frames,
                     const std::function<std::optional<RecordingFrame>(int)>& advance) {
  OffscreenRenderer renderer;
  renderer.initialize(sim);
  Encoder encoder;
  encoder.open(output);
  for (int i = 0; i < frames; ++i) {
    const auto frame = advance(i);
    if (!frame) break;
    encoder.write(renderer.render(sim, *frame));
  }
  encoder.finish();
}

int MujocoSim::runRecording(double duration, const std::string& output, const std::string& command_script) {
  const int frame_count = frameIndex(duration);
  if (frame_count == 0 || config_.decimation != kStepsPerFrame)
    throw std::invalid_argument("recording needs at least one frame and a 50 Hz policy");
  const auto events = parseScript(command_script, frame_count);
  std::size_t next = 0;
  recordOffscreen(*this, output, frame_count, [&](int frame) {
    if (next < events.size() && events[next].frame == frame) {
      const auto& event = events[next++];
      if (event.command) setCommand(*event.command);
      else emergencyStop("scripted_e_stop");
    }
    bool push = false;
    // 以仿真步数为时钟。每十步录一帧，急停后仍录制纯阻尼阶段。
    for (int substep = 0; substep < kStepsPerFrame; ++substep) {
      step(true);
      const auto* force = data_->xfrc_applied + 6 * pelvis_body_id_;
      push |= state_ == State::RL_WALK && (force[0] != 0 || force[1] != 0 || force[2] != 0);
    }
    const auto velocity = bodyLinearVelocity();
    char hud[256];
    std::snprintf(hud, sizeof(hud), "%s   |   sim_time %.2f s\nCmd (vx, vy, wz)  %+.2f  %+.2f  %+.2f\n"
                  "Vel (vx, vy, wz)  %+.2f  %+.2f  %+.2f",
                  stateName(state_), data_->time, command_[0], command_[1], command_[2],
                  velocity.x(), velocity.y(), bodyAngularVelocity().z());
    return RecordingFrame{hud, push};
  });
  printReport(termination_reason_.empty() ? "duration_reached" : termination_reason_);
  std::cout << "Recorded " << frame_count << " frames, 1280x720 @ 50 fps: " << output << '\n';
  return state_ == State::E_STOP && termination_reason_ != "scripted_e_stop" ? 2 : 0;
}
}  // namespace g1
