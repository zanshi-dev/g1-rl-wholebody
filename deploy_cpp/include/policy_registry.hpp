#pragma once

#include "action_sync.hpp"
#include "deploy_config.hpp"
#include "obs_buffer.hpp"
#include "onnx_policy.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g1::wholebody {

struct PolicyResult {
    Action raw_action{};
    PositionCommand physical_command{};
};

class PolicyRegistry {
public:
    void add(
        const std::string& id,
        const std::string& onnx_path,
        const std::string& config_path
    ) {
        if (id.empty() || contains(id))
            throw std::invalid_argument(
                "Empty or duplicate policy id"
            );

        auto cfg = DeployConfig::load(config_path, true);

        if (cfg.decimation != kDecimation)
            throw std::invalid_argument(
                "Registry requires 50 Hz policies"
            );

        // Validate that all configured SDK names
        // correspond to the canonical robot joint set.
        for (const auto& n : cfg.joint_names) {
            const auto& canonical = sdkJointNames();

            if (std::find(
                    canonical.begin(),
                    canonical.end(), n
                ) == canonical.end())
                throw std::invalid_argument(
                    "Unknown SDK joint name: " + n
                );
        }

        for (const auto scale : cfg.action_scale) {
            if (!std::isfinite(scale) || scale <= 0.0)
                throw std::invalid_argument(
                    "Action scale must be positive"
                );
        }

        auto entry = std::make_unique<Entry>(
            std::move(cfg),
            onnx_path
        );

        policies_.emplace(id, std::move(entry));
    }

    bool contains(const std::string& id) const {
        return policies_.find(id) != policies_.end();
    }

    std::size_t size() const {
        return policies_.size();
    }

    const DeployConfig& config(
        const std::string& id
    ) const {
        return find(id).config;
    }

    void reset(const std::string& id) {
        find(id).history.reset();
    }

    PolicyResult infer(
        const std::string& id,
        const std::vector<std::vector<float>>& raw_terms
    ) {
        auto& e = find(id);

        const auto obs = e.history.push(raw_terms);

        PolicyResult result;
        result.raw_action = e.policy.infer(obs);

        // ONNX actions, scales, offsets and clips use
        // policy order; gains use configured SDK order.
        for (std::size_t p = 0;
             p < kWholebodyJoints; ++p) {

            const auto s = static_cast<std::size_t>(
                e.config.joint_ids_map[p]
            );

            const auto& name = e.config.joint_names[s];
            const auto& canonical = sdkJointNames();

            const auto dst = std::find(
                canonical.begin(),
                canonical.end(),
                name
            );

            if (dst == canonical.end())
                throw std::runtime_error(
                    "Joint mapping failed"
                );

            const auto j = static_cast<std::size_t>(
                dst - canonical.begin()
            );

            const double target =
                e.config.action_offset[p]
                + e.config.action_scale[p]
                * result.raw_action[p];

            // Preserve legacy deployed target clipping.
            result.physical_command.target[j] =
                e.config.action_clip[p].apply(target);

            result.physical_command.kp[j] =
                e.config.stiffness[s];

            result.physical_command.kd[j] =
                e.config.damping[s];
        }

        validate_command(result.physical_command);

        return result;
    }

private:
    struct Entry {
        DeployConfig config;
        ObsBuffer history;
        OnnxPolicy policy;

        Entry(
            DeployConfig cfg,
            const std::string& model
        )
            : config(std::move(cfg)),
              history(config.observations),
              policy(model, config.observationSize()) {}
    };

    Entry& find(const std::string& id) {
        return *policies_.at(id);
    }

    const Entry& find(const std::string& id) const {
        return *policies_.at(id);
    }

    std::unordered_map<
        std::string,
        std::unique_ptr<Entry>
    > policies_;
};

}  // namespace g1::wholebody
