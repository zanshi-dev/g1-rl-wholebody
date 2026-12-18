#include "policy_registry.hpp"

#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace g1;
using namespace g1::wholebody;
namespace fs = std::filesystem;

static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

static std::vector<std::vector<float>>
zero_observation(const DeployConfig& cfg) {
    std::vector<std::vector<float>> raw;

    for (const auto& term : cfg.observations)
        raw.emplace_back(term.dimension(), 0.0f);

    return raw;
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "repository root required");

        const fs::path root(argv[1]);

        const auto baseline = root /
            "policies/v2_baseline_v2_seed42";

        const auto fixtures = root /
            "deploy_cpp/tests/fixtures";

        const auto loco_onnx =
            (baseline / "exported/policy.onnx").string();

        const auto loco_yaml =
            (baseline / "params/deploy.yaml").string();

        const auto motion_onnx =
            (fixtures / "motion_track_stub.onnx").string();

        const auto motion_yaml =
            (fixtures / "motion_track_stub.yaml").string();

        PolicyRegistry registry;

        registry.add("LOCO_V2", loco_onnx, loco_yaml);

        registry.add(
            "MOTION_STUB",
            motion_onnx,
            motion_yaml
        );

        require(registry.size() == 2,
                "registry size mismatch");

        require(
            registry.config("LOCO_V2").observationSize()
                == 480,
            "legacy observation size"
        );

        require(
            registry.config("MOTION_STUB").observationSize()
                == 273,
            "motion observation size"
        );

        std::cout << "PASS: independent 480/273 schemas\n";

        // Compare legacy inference against the original API.
        const auto cfg = DeployConfig::load(loco_yaml);

        OnnxPolicy legacy(loco_onnx);
        ObsBuffer legacy_history(cfg.observations);

        auto loco_raw = zero_observation(cfg);

        // First history frame and subsequent updates.
        for (int t = 0; t < 8; ++t) {
            loco_raw[0][0] = 0.01f * t;

            const auto expected = legacy.infer(
                legacy_history.push(loco_raw)
            );

            const auto actual = registry.infer(
                "LOCO_V2", loco_raw
            );

            require(
                expected == actual.raw_action,
                "legacy action parity"
            );
        }

        std::cout << "PASS: legacy API action parity\n";

        // Deterministic motion actor.
        const auto& mcfg =
            registry.config("MOTION_STUB");

        auto motion_raw = zero_observation(mcfg);

        motion_raw[0][0] = 0.5f;

        const auto a = registry.infer(
            "MOTION_STUB", motion_raw
        );

        require(a.raw_action[0] == 0.5f,
                "stub actor output");

        const auto sdk =
            static_cast<std::size_t>(
                mcfg.joint_ids_map[0]
            );

        const double expected =
            mcfg.action_clip[0].apply(
                mcfg.action_offset[0]
                + 0.5 * mcfg.action_scale[0]
            );

        require(
            std::abs(
                a.physical_command.target[sdk]
                - expected
            ) < 1e-12,
            "physical target mapping"
        );

        require(
            a.physical_command.kp[sdk]
                == mcfg.stiffness[sdk],
            "physical gain mapping"
        );

        std::cout << "PASS: motion action decoding\n";

        // Loading the motion schema through the legacy
        // simulator API must fail.
        bool rejected = false;

        try {
            DeployConfig::load(motion_yaml);
        } catch (const std::exception&) {
            rejected = true;
        }

        require(rejected,
                "legacy API accepted motion config");

        // Explicit model signature mismatch.
        rejected = false;

        try {
            OnnxPolicy wrong(motion_onnx, 480);
        } catch (const std::exception&) {
            rejected = true;
        }

        require(rejected,
                "wrong ONNX input dimension accepted");

        rejected = false;

        try {
            registry.add(
                "LOCO_V2",
                loco_onnx,
                loco_yaml
            );
        } catch (const std::exception&) {
            rejected = true;
        }

        require(rejected,
                "duplicate policy id accepted");

        rejected = false;

        try {
            DeployConfig::load(
                (fixtures / "motion_track_bad_order.yaml").string(),
                true
            );
        } catch (const std::exception& e) {
            rejected = std::string(e.what()).find(
                "observation term order mismatch"
            ) != std::string::npos;
        }

        require(rejected,
                "incorrect motion term order accepted");

        std::cout << "PASS: invalid registry contracts\\n";

        // Activity in the motion policy must not advance
        // or reset the locomotion history.
        registry.reset("MOTION_STUB");

        loco_raw[0][0] = 0.33f;

        const auto expected_loco = legacy.infer(
            legacy_history.push(loco_raw)
        );

        const auto actual_loco = registry.infer(
            "LOCO_V2", loco_raw
        );

        require(
            expected_loco == actual_loco.raw_action,
            "cross-policy history contamination"
        );

        std::cout << "PASS: isolated policy histories\n";

        std::cout << "ALL POLICY REGISTRY TESTS PASSED\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}
