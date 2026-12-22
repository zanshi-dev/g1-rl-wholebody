#pragma once

#include <functional>
#include <optional>
#include <string>

namespace g1 {
class MujocoSim;

struct RecordingFrame {
  std::string hud;
  bool push = false;
};

void recordOffscreen(MujocoSim& sim, const std::string& output, int frames,
                     const std::function<std::optional<RecordingFrame>(int)>& advance);
}  // namespace g1
