#pragma once

#include <algorithm>

namespace g1 {

struct MotorTorque {
  double applied;
  bool saturated;
};

inline MotorTorque clipMotorTorque(double raw, double velocity, double limit,
                                   double saturation, double speed_limit) {
  double low = -limit, high = limit;
  if (speed_limit > 0.0) {
    const double speed = velocity / speed_limit;
    high = std::clamp(saturation * (1.0 - speed), 0.0, limit);
    low = std::clamp(saturation * (-1.0 - speed), -limit, 0.0);
  }
  return {std::clamp(raw, low, high), (raw > 0.0 && raw >= high) || (raw < 0.0 && raw <= low)};
}

}  // namespace g1
