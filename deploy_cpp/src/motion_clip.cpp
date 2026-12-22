#include "motion_clip.hpp"

#include <openssl/crypto.h>
#include <openssl/evp.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace g1::wholebody {
namespace {
constexpr std::size_t kHeader = 16, kDigest = 32, kBytesPerFrame = 4 * (2 * kJoints + 4 + 3);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::uint32_t littleUInt(const unsigned char* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
      (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}

template <class Frame>
void readBlock(std::vector<Frame>& block, std::size_t frames, const unsigned char*& cursor) {
  block.resize(frames);
  for (auto& row : block) {
    for (float& value : row) {
      const auto bits = littleUInt(cursor);
      std::memcpy(&value, &bits, sizeof(value));
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite G1M sample");
      cursor += sizeof(value);
    }
  }
}
}  // namespace

MotionClip MotionClip::load(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open G1M: " + path.string());
  std::array<unsigned char, kHeader> header{};
  if (!input.read(reinterpret_cast<char*>(header.data()), header.size()) ||
      std::memcmp(header.data(), "G1M\0", 4) != 0 || littleUInt(header.data() + 4) != 1 ||
      littleUInt(header.data() + 12) != 50)
    throw std::runtime_error("invalid G1M magic, version or fps: " + path.string());

  const auto frames = littleUInt(header.data() + 8);
  const std::uintmax_t payload = kHeader + std::uintmax_t{kBytesPerFrame} * frames;
  if (frames < 2 || payload + kDigest != std::filesystem::file_size(path) ||
      payload + kDigest > std::numeric_limits<std::streamsize>::max() ||
      payload + kDigest > std::numeric_limits<std::size_t>::max())
    throw std::runtime_error("invalid G1M length: " + path.string());

  std::vector<unsigned char> bytes(static_cast<std::size_t>(payload + kDigest));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
    throw std::runtime_error("truncated G1M: " + path.string());
  std::array<unsigned char, kDigest> expected{};
  unsigned int digest_size = 0;
  if (EVP_Digest(bytes.data(), payload, expected.data(), &digest_size, EVP_sha256(), nullptr) != 1 ||
      digest_size != kDigest || CRYPTO_memcmp(expected.data(), bytes.data() + payload, kDigest) != 0)
    throw std::runtime_error("G1M SHA-256 mismatch: " + path.string());

  MotionClip clip;
  const auto* cursor = bytes.data() + kHeader;
  readBlock(clip.joint_pos_, frames, cursor);
  readBlock(clip.joint_vel_, frames, cursor);
  readBlock(clip.anchor_quat_, frames, cursor);
  readBlock(clip.anchor_pos_, frames, cursor);
  for (const auto& q : clip.anchor_quat_) {
    double norm_sq = 0;
    for (float x : q) norm_sq += double(x) * x;
    if (std::abs(std::sqrt(norm_sq) - 1.0) > 1e-3)
      throw std::runtime_error("invalid G1M anchor quaternion: " + path.string());
  }
  return clip;
}

}  // namespace g1::wholebody
