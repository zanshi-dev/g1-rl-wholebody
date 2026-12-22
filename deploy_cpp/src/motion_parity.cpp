#include "policy_registry.hpp"

#include <iomanip>
#include <iostream>
#include <sstream>

namespace {

double number(std::istream& input) {
  double value;
  if (!(input >> value) || !std::isfinite(value)) throw std::invalid_argument("invalid parity sample");
  return value;
}

Eigen::Quaterniond quaternion(std::istream& input) {
  const double w = number(input), x = number(input), y = number(input), z = number(input);
  Eigen::Quaterniond q(w, x, y, z);
  if (q.norm() < 1e-8) throw std::invalid_argument("invalid parity quaternion");
  return q.normalized();
}

template <class Values>
void print(const Values& values) {
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) std::cout << ' ';
    std::cout << values[i];
  }
  std::cout << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: g1_motion_parity POLICY.onnx DEPLOY.yaml CLIP.g1m");
    using namespace g1::wholebody;
    MotionTrackSlot slot(g1::DeployConfig::loadMotion(argv[2]), argv[1]);
    slot.addClip("parity", MotionClip::load(argv[3]));
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (std::string row; std::getline(std::cin, row);) {
      std::istringstream input(row);
      std::size_t frame;
      if (!(input >> frame)) throw std::invalid_argument("missing parity frame");
      const auto initial = quaternion(input);
      RobotObservation sample;
      sample.pelvis = quaternion(input);
      for (int i = 0; i < 3; ++i) sample.angular[i] = number(input);
      sample.gravity = sample.pelvis.conjugate() * Eigen::Vector3d(0, 0, -1);
      for (std::size_t p = 0; p < g1::kJoints; ++p) sample.q[slot.sdkIndex(p)] = number(input);
      for (std::size_t p = 0; p < g1::kJoints; ++p) sample.qdot[slot.sdkIndex(p)] = number(input);
      g1::Action last_action{};
      for (auto& x : last_action) x = static_cast<float>(number(input));
      input >> std::ws;
      if (!input.eof()) throw std::invalid_argument("extra parity sample fields");

      slot.reset();
      slot.begin("parity", initial);
      slot.setFrame(frame);
      slot.setLastAction(last_action);
      const auto obs = slot.observe(sample);
      print(obs);
      print(slot.infer(obs).raw_action);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
