#include "onnx_policy.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("Usage: test_onnx_parity POLICY.onnx INPUT.f32 OUTPUT.f32");
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE float32 required");
    g1::OnnxPolicy policy(argv[1]);
    std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open input file");
    const auto bytes = input.tellg();
    constexpr std::streamoff frame_bytes = g1::kObservations * sizeof(float);
    if (bytes <= 0 || bytes % frame_bytes != 0) throw std::runtime_error("input must contain whole [1,480] float32 samples");
    input.seekg(0);
    std::ofstream output(argv[3], std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot open output file");
    const auto samples = bytes / frame_bytes;
    std::vector<float> observation(g1::kObservations);
    for (std::streamoff i = 0; i < samples; ++i) {
      if (!input.read(reinterpret_cast<char*>(observation.data()), frame_bytes)) throw std::runtime_error("input read failed");
      const auto action = policy.infer(observation);
      output.write(reinterpret_cast<const char*>(action.data()), action.size() * sizeof(float));
      if (!output) throw std::runtime_error("output write failed");
    }
    output.close();
    if (!output) throw std::runtime_error("output close failed");
    std::cout << "C++ ONNX Runtime " << Ort::GetVersionString() << ": " << samples
              << " samples, obs [1,480] -> actions [1,29], float32\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Parity error: " << error.what() << '\n';
    return 1;
  }
}
