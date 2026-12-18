#include "policy_blender.hpp"
#include "action_sync.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace g1::wholebody;

static void require(bool condition, const char* msg) {
    if (!condition) {
        throw std::runtime_error(msg);
    }
}

static void near(
    double actual,
    double expected,
    double tolerance,
    const char* msg
) {
    require(
        std::isfinite(actual) &&
        std::abs(actual - expected) <= tolerance,
        msg
    );
}

static PositionCommand command(
    double target,
    double kp,
    double kd
) {
    PositionCommand c;
    c.target.fill(target);
    c.kp.fill(kp);
    c.kd.fill(kd);
    return c;
}

static void test_blend_clock() {
    PolicyBlender blender;

    const auto a = command(0.0, 100.0, 2.0);
    const auto b = command(0.8, 200.0, 4.0);

    blender.begin();

    near(blender.weight(), 0.0, 0.0,
         "start weight");

    int intervals = 0;
    double previous = -1.0;

    while (blender.active()) {
        const double w = blender.weight();

        require(w >= previous,
                "weight must be monotonic");

        previous = w;

        const auto out = blender.sample(a, b);

        near(out.target[0], 0.8 * w,
             1e-12, "target blend");

        near(out.kp[0], 100.0 + 100.0 * w,
             1e-12, "kp blend");

        near(out.kd[0], 2.0 + 2.0 * w,
             1e-12, "kd blend");

        if (intervals == 60) {
            near(w, 0.5, 1e-12,
                 "midpoint weight");
        }

        blender.advance();
        ++intervals;
    }

    require(intervals == 120,
            "exactly 120 physics intervals");

    near(blender.elapsed_seconds(),
         0.24, 1e-12, "blend duration");

    near(blender.weight(), 1.0, 0.0,
         "final weight");

    const auto final = blender.sample(a, b);

    require(final.target == b.target,
            "exact destination targets");

    require(final.kp == b.kp,
            "exact destination gains");

    require(final.kd == b.kd,
            "exact destination damping");

    blender.advance();

    require(blender.elapsed_steps() == 120,
            "clock must remain saturated");

    // Reverse transition can be started.
    blender.begin();

    require(blender.active(),
            "reverse transition start");

    const auto reverse = blender.sample(b, a);

    require(reverse.target == b.target,
            "reverse initial endpoint");

    std::cout << "PASS: 120-step blend clock and endpoints\n";
}

static void test_invalid_command() {
    PolicyBlender blender;

    auto a = command(0.0, 100.0, 2.0);
    auto b = command(0.5, 100.0, 2.0);

    blender.begin();

    bool rejected = false;

    try {
        blender.begin();
    } catch (const std::logic_error&) {
        rejected = true;
    }

    require(rejected,
            "reject overlapping transition");

    a.target[0] =
        std::numeric_limits<double>::quiet_NaN();

    rejected = false;

    try {
        blender.sample(a, b);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "reject NaN");

    a.target[0] = 0.0;
    b.kp[3] = -1.0;

    rejected = false;

    try {
        blender.sample(a, b);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "reject negative gain");

    std::cout << "PASS: invalid input rejection\n";
}

static void test_action_sync() {
    ActionCodec codec;

    codec.offset.fill(0.1);
    codec.scale.fill(0.25);

    // Synthetic bounds for unit testing only.
    codec.lower.fill(-1.0);
    codec.upper.fill(1.0);

    JointVector target;
    target.fill(0.1);

    target[0] = 0.225;
    target[1] = 0.6;
    target[2] = -0.4;

    const auto result = reconstruct_last_action(
        target, codec
    );

    near(result.raw[0], 0.5, 1e-12,
         "normal inverse action");

    near(result.raw[1], 2.0, 1e-12,
         "positive overflow");

    near(result.raw[2], -2.0, 1e-12,
         "negative overflow");

    near(result.clipped[1], 1.0, 0.0,
         "upper clipping");

    near(result.clipped[2], -1.0, 0.0,
         "lower clipping");

    require(result.clipped_joints == 2,
            "clipped joint count");

    near(result.clipped_ratio(),
         2.0 / 29.0, 1e-12,
         "clipped joint ratio");

    near(result.max_clip_delta, 1.0,
         1e-12, "max clip delta");

    codec.scale[5] = 0.0;

    bool rejected = false;

    try {
        reconstruct_last_action(target, codec);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "reject zero scale");

    std::cout << "PASS: action synchronization and clipping\n";
}

int main() {
    try {
        test_blend_clock();
        test_invalid_command();
        test_action_sync();

        std::cout << "ALL POLICY BLENDER TESTS PASSED\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';

        return 1;
    }
}
