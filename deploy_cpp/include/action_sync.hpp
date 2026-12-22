#pragma once

#include "policy_blender.hpp"

#include <limits>

namespace g1::wholebody {

struct ActionCodec {
    JointVector offset{};
    JointVector scale{};

    // These bounds must be supplied by the caller.
    // In deployment, they require training calibration.
    JointVector lower{};
    JointVector upper{};
};

struct ActionSyncResult {
    JointVector raw{};
    JointVector clipped{};

    std::size_t clipped_joints = 0;
    double max_clip_delta = 0.0;

    double clipped_ratio() const {
        return static_cast<double>(clipped_joints)
            / kWholebodyJoints;
    }
};

inline ActionSyncResult reconstruct_last_action(
    const JointVector& applied_target,
    const ActionCodec& codec
) {
    ActionSyncResult result;

    for (std::size_t i = 0; i < kWholebodyJoints; ++i) {
        const double target = applied_target[i];
        const double offset = codec.offset[i];
        const double scale = codec.scale[i];
        const double lo = codec.lower[i];
        const double hi = codec.upper[i];

        if (!std::isfinite(target) ||
            !std::isfinite(offset) ||
            !std::isfinite(scale) ||
            std::isnan(lo) || std::isnan(hi)) {
            throw std::invalid_argument(
                "Non-finite action synchronization input"
            );
        }

        if (scale <= 1e-12 || lo > hi || lo == std::numeric_limits<double>::infinity() ||
            hi == -std::numeric_limits<double>::infinity()) {
            throw std::invalid_argument(
                "Invalid action codec"
            );
        }

        const double raw = (target - offset) / scale;

        if (!std::isfinite(raw)) {
            throw std::runtime_error(
                "Non-finite reconstructed action"
            );
        }

        const double clipped = std::clamp(raw, lo, hi);

        result.raw[i] = raw;
        result.clipped[i] = clipped;

        const double delta = std::abs(raw - clipped);

        if (delta > 1e-12) {
            ++result.clipped_joints;
        }

        result.max_clip_delta = std::max(
            result.max_clip_delta, delta
        );
    }

    return result;
}

}  // namespace g1::wholebody
