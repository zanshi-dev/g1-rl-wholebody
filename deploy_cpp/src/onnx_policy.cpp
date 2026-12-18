#include "onnx_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace g1 {
OnnxPolicy::OnnxPolicy(
    const std::string& path,
    std::size_t observation_size)
    : env_(ORT_LOGGING_LEVEL_WARNING, "g1_sim2sim"),
      memory_(Ort::MemoryInfo::CreateCpu(
          OrtArenaAllocator, OrtMemTypeDefault)) {
  if (observation_size == 0 || observation_size > 8192)
    throw std::invalid_argument("invalid observation size");

  input_.resize(observation_size);
  input_shape_[1] = static_cast<int64_t>(observation_size);
  // 单线程顺序执行并关闭忙等，避免推理线程抢占 500 Hz 物理控制。
  options_.SetIntraOpNumThreads(1);
  options_.SetInterOpNumThreads(1);
  options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  options_.AddConfigEntry("session.intra_op.allow_spinning", "0");
  options_.AddConfigEntry("session.inter_op.allow_spinning", "0");
  session_ = Ort::Session(env_, path.c_str(), options_);  // 默认仅 CPU EP
  if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
    throw std::runtime_error("policy must have exactly one input and one output");
  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name = session_.GetInputNameAllocated(0, allocator);
  const auto output_name = session_.GetOutputNameAllocated(0, allocator);
  // TypeInfo 必须存活到 TensorTypeAndShapeInfo 使用结束。
  const auto input_type = session_.GetInputTypeInfo(0);
  const auto output_type = session_.GetOutputTypeInfo(0);
  const auto input_info = input_type.GetTensorTypeAndShapeInfo();
  const auto output_info = output_type.GetTensorTypeAndShapeInfo();
  if (std::string(input_name.get()) != "obs" || std::string(output_name.get()) != "actions" ||
      input_info.GetShape() != std::vector<int64_t>{1, input_shape_[1]} ||
      output_info.GetShape() != std::vector<int64_t>{1, 29} ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    throw std::runtime_error(
        "policy signature mismatch: expected float32 obs [1,"
        + std::to_string(observation_size)
        + "] -> actions [1,29]");
  input_tensor_ = Ort::Value::CreateTensor<float>(memory_, input_.data(), input_.size(), input_shape_.data(), 2);
  output_tensor_ = Ort::Value::CreateTensor<float>(memory_, output_.data(), output_.size(), output_shape_.data(), 2);
}

Action OnnxPolicy::infer(const std::vector<float>& observation) {
  if (observation.size() != input_.size())
    throw std::invalid_argument("policy observation size mismatch");
  for (const float x : observation)
    if (!std::isfinite(x)) throw std::runtime_error("non-finite policy input");
  std::copy(observation.begin(), observation.end(), input_.begin());
  const char* input_names[] = {"obs"};
  const char* output_names[] = {"actions"};
  const auto start = std::chrono::steady_clock::now();
  session_.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor_, 1, output_names, &output_tensor_, 1);
  last_inference_us_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  for (const float x : output_)
    if (!std::isfinite(x)) throw std::runtime_error("non-finite policy output");
  return output_;
}
}  // namespace g1
