#pragma once

#include "deploy_config.hpp"
#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

namespace g1 {
class OnnxPolicy {
 public:
  explicit OnnxPolicy(
      const std::string& path,
      std::size_t observation_size = kObservations);
  std::size_t observationSize() const {
    return input_.size();
  }
  // Ort::Value 引用成员数组的内存地址，因此对象禁止复制或移动。
  OnnxPolicy(const OnnxPolicy&) = delete;
  OnnxPolicy& operator=(const OnnxPolicy&) = delete;
  OnnxPolicy(OnnxPolicy&&) = delete;
  OnnxPolicy& operator=(OnnxPolicy&&) = delete;
  Action infer(const std::vector<float>& observation);
  double lastInferenceUs() const { return last_inference_us_; }

 private:
  Ort::Env env_;
  Ort::SessionOptions options_;
  Ort::Session session_{nullptr};
  Ort::MemoryInfo memory_;
  std::array<int64_t, 2> input_shape_{1, kObservations};
  std::array<int64_t, 2> output_shape_{1, kJoints};
  std::vector<float> input_;
  Action output_{};
  Ort::Value input_tensor_{nullptr}, output_tensor_{nullptr};
  double last_inference_us_ = 0.0;
};
}  // namespace g1
