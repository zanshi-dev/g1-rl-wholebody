#pragma once

#include "deploy_config.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace g1 {
class RingBuffer {
 public:
  RingBuffer(std::size_t dimension, std::size_t history)
      : dimension_(dimension), history_(history), storage_(dimension * history) {
    if (!dimension || !history) throw std::invalid_argument("ring buffer dimensions must be positive");
  }
  void reset() { initialized_ = false; next_ = 0; }
  void push(const std::vector<float>& frame) {
    if (frame.size() != dimension_) throw std::invalid_argument("ring buffer frame dimension mismatch");
    // reset 后首帧回填全部历史，严格复现 Isaac Lab CircularBuffer 的初始化语义。
    if (!initialized_) {
      for (std::size_t h = 0; h < history_; ++h)
        std::copy(frame.begin(), frame.end(), storage_.begin() + h * dimension_);
      initialized_ = true;
      next_ = 0;
    } else {
      std::copy(frame.begin(), frame.end(), storage_.begin() + next_ * dimension_);
      next_ = (next_ + 1) % history_;
    }
  }
  void appendFlattened(std::vector<float>& output) const {
    if (!initialized_) throw std::logic_error("cannot read history before first push");
    // next_ 指向最旧帧，按 [t-H+1 .. t] 输出，每帧内保持分量顺序。
    for (std::size_t h = 0; h < history_; ++h) {
      const auto start = storage_.begin() + ((next_ + h) % history_) * dimension_;
      output.insert(output.end(), start, start + dimension_);
    }
  }

 private:
  std::size_t dimension_, history_, next_ = 0;
  std::vector<float> storage_;
  bool initialized_ = false;
};

class ObsBuffer {
 public:
  explicit ObsBuffer(const std::vector<ObservationTerm>& terms) : terms_(terms) {
    for (const auto& term : terms_) buffers_.emplace_back(term.dimension(), term.history_length);
  }
  void reset() { for (auto& buffer : buffers_) buffer.reset(); }
  std::vector<float> push(const std::vector<std::vector<float>>& raw_terms) {
    if (raw_terms.size() != terms_.size()) throw std::invalid_argument("observation term count mismatch");
    // 先校验，避免异常造成各 term 历史不同步。
    for (std::size_t t = 0; t < terms_.size(); ++t) {
      if (raw_terms[t].size() != terms_[t].dimension()) throw std::invalid_argument("observation dimension mismatch");
      for (const float x : raw_terms[t])
        if (!std::isfinite(x)) throw std::runtime_error("non-finite actor observation");
    }
    // Process and validate every term before updating history.
    auto processed = raw_terms;

    std::size_t total_size = 0;

    for (std::size_t t = 0; t < terms_.size(); ++t) {
      auto& frame = processed[t];

      for (std::size_t i = 0; i < frame.size(); ++i) {
        frame[i] = static_cast<float>(
            terms_[t].clip[i].apply(frame[i])
            * terms_[t].scale[i]);

        if (!std::isfinite(frame[i]))
          throw std::runtime_error(
              "observation scaling overflow");
      }

      total_size +=
          terms_[t].dimension() * terms_[t].history_length;
    }

    std::vector<float> flattened;
    flattened.reserve(total_size);

    for (std::size_t t = 0; t < terms_.size(); ++t) {
      buffers_[t].push(processed[t]);
      buffers_[t].appendFlattened(flattened);
    }

    return flattened;
  }

 private:
  std::vector<ObservationTerm> terms_;
  std::vector<RingBuffer> buffers_;
};
}  // namespace g1
