#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace g1::wholebody {

constexpr std::size_t kWholebodyJoints = 29;
constexpr int kPhysicsHz = 500;
constexpr int kPolicyHz = 50;
constexpr int kDecimation = kPhysicsHz / kPolicyHz;
constexpr int kBlendSteps = 120;
constexpr double kPi = 3.14159265358979323846;

static_assert(kPhysicsHz % kPolicyHz == 0);
static_assert(kBlendSteps % kDecimation == 0);

using JointVector = std::array<double, kWholebodyJoints>;

// All vectors must use canonical SDK joint order.
struct PositionCommand {
    JointVector target{};
    JointVector kp{};
    JointVector kd{};
};

inline void validate_command(const PositionCommand& cmd) {
    for (std::size_t i = 0; i < kWholebodyJoints; ++i) {
        if (!std::isfinite(cmd.target[i]) ||
            !std::isfinite(cmd.kp[i]) ||
            !std::isfinite(cmd.kd[i])) {
            throw std::invalid_argument(
                "Non-finite position command"
            );
        }

        if (cmd.kp[i] < 0.0 || cmd.kd[i] < 0.0) {
            throw std::invalid_argument(
                "Negative PD gain"
            );
        }
    }
}

class PolicyBlender {
public:
    explicit PolicyBlender(int steps = kBlendSteps) : steps_(steps), step_(steps) {
        if (steps < 0) throw std::invalid_argument("negative blend length");
    }
    void begin() {
        if (active()) {
            throw std::logic_error(
                "Policy transition already active"
            );
        }

        step_ = 0;
    }

    bool active() const {
        return step_ < steps_;
    }

    int elapsed_steps() const {
        return step_;
    }

    double elapsed_seconds() const {
        return static_cast<double>(step_) / kPhysicsHz;
    }

    double weight() const {
        if (step_ >= steps_) {
            return 1.0;
        }

        const double u =
            static_cast<double>(step_) / steps_;

        return 0.5 * (1.0 - std::cos(kPi * u));
    }

    PositionCommand sample(
        const PositionCommand& source,
        const PositionCommand& destination
    ) const {
        validate_command(source);
        validate_command(destination);

        const double w = weight();

        if (w == 0.0) {
            return source;
        }

        if (w == 1.0) {
            return destination;
        }

        PositionCommand out;

        for (std::size_t i = 0; i < kWholebodyJoints; ++i) {
            out.target[i] =
                (1.0 - w) * source.target[i]
                + w * destination.target[i];

            out.kp[i] =
                (1.0 - w) * source.kp[i]
                + w * destination.kp[i];

            out.kd[i] =
                (1.0 - w) * source.kd[i]
                + w * destination.kd[i];
        }

        validate_command(out);

        return out;
    }

    // Advance exactly once per completed physics step.
    void advance() {
        if (step_ < steps_) {
            ++step_;
        }
    }

private:
    int steps_, step_;
};

}  // namespace g1::wholebody
