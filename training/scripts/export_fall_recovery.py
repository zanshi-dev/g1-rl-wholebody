#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "training"))

from g1_wholebody.fall_recovery.multi_critic_ppo import (
    MultiCriticActorCritic,
)

from g1_wholebody.fall_recovery.export import (
    export_recovery_actor,
)

from g1_wholebody.fall_recovery.asset_contract import (
    ASSET_HASHES,
    POOL_HASHES,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint", required=True, type=Path
    )

    parser.add_argument(
        "--output-dir", required=True, type=Path
    )

    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    metadata = checkpoint["metadata"]

    if (
        metadata["asset_hashes"] != ASSET_HASHES
        or metadata["pool_hashes"] != POOL_HASHES
        or metadata["actor_dim"] != 466
        or metadata["critic_dim"] != 481
        or metadata["action_dim"] != 29
    ):
        raise RuntimeError("Checkpoint contract mismatch")

    model = MultiCriticActorCritic(
        critic_mode=metadata["critic_mode"]
    )

    model.load_state_dict(
        checkpoint["algorithm"]["model"],
        strict=True,
    )

    report = export_recovery_actor(
        model, args.output_dir
    )

    print(json.dumps(report, indent=2))

    print("RECOVERY ONNX EXPORT: PASS")


if __name__ == "__main__":
    main()
