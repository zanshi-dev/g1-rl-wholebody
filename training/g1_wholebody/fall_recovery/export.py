"""Independent 466D Recovery actor export and deployment contract."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from g1_locomotion.contracts import (
    POLICY_JOINT_NAMES,
    SDK_JOINT_NAMES,
)

from .asset_contract import ROOT, ASSET_HASHES, sha256_file

from .deploy_contract import (
    load_frozen_baseline_deploy,
    reorder_joints,
)

from .observations import (
    OBS_TERMS,
    ACTION_SCALE,
    ACTION_CLIP,
    BETA_DEFAULT,
    HISTORY_LENGTH,
    STEP_DT,
)


def build_deployment_config(root=ROOT):

    base = load_frozen_baseline_deploy(root)

    raw = yaml.safe_load(
        base.source_path.read_text()
    )

    def policy_vector(name):
        return reorder_joints(
            np.asarray(raw[name], dtype=np.float64),
            SDK_JOINT_NAMES,
            POLICY_JOINT_NAMES,
        )

    velocity = policy_vector("velocity_limit")
    saturation = policy_vector("saturation_effort")

    # V2 actuator source defines saturation_effort
    # as exactly 1.2 times rated effort_limit.
    effort = saturation / 1.2

    return {
        "schema_version": 1,
        "policy_type": "fall_recovery",
        "joint_order": "policy",
        "joint_names": list(POLICY_JOINT_NAMES),
        "observation_dim": 466,
        "action_dim": 29,
        "history_length": HISTORY_LENGTH,
        "history_layout": "term_major",
        "observations": [
            {
                "name": name,
                "dim": dim,
                "scale": scale,
            }
            for name, dim, scale in OBS_TERMS
        ],
        "beta_observation_index": 465,
        "beta_default": BETA_DEFAULT,
        "action_scale": ACTION_SCALE,
        "action_clip": ACTION_CLIP,
        "last_action_semantics": "clipped_action",
        "default_joint_pos": list(base.default_joint_pos),
        "stiffness": list(base.stiffness),
        "damping": list(base.damping),
        "effort_limit": effort.tolist(),
        "saturation_effort": saturation.tolist(),
        "velocity_limit": velocity.tolist(),
        "step_dt": STEP_DT,
        "nominal_physics_dt": 0.002,
        "nominal_episode_s": 8.0,
        "assist_force_n": 0.0,
        "actor_observation_normalization": False,
        "baseline_deploy_sha256": base.source_sha256,
        "asset_hashes": ASSET_HASHES,
    }


def export_recovery_actor(model, output_dir, root=ROOT):

    import onnx
    import onnxruntime as ort

    output_dir = Path(output_dir)

    exported = output_dir / "exported"
    params = output_dir / "params"

    exported.mkdir(parents=True, exist_ok=True)
    params.mkdir(parents=True, exist_ok=True)

    actor = copy.deepcopy(model.actor).cpu().eval()

    dummy = torch.zeros(1, 466, dtype=torch.float32)
    dummy[:, -1] = BETA_DEFAULT

    policy = exported / "policy.onnx"

    torch.onnx.export(
        actor,
        dummy,
        str(policy),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    onnx.checker.check_model(
        onnx.load(str(policy))
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(policy),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    if session.get_inputs()[0].shape != [1, 466]:
        raise RuntimeError("Unexpected ONNX input shape")

    if session.get_outputs()[0].shape != [1, 29]:
        raise RuntimeError("Unexpected ONNX output shape")

    generator = torch.Generator().manual_seed(42)

    samples = torch.randn(
        128, 466, generator=generator
    )

    samples[:, -1] = (
        0.4 + 0.4 * torch.rand(128, generator=generator)
    )

    with torch.no_grad():
        expected = actor(samples).numpy()

    actual = np.concatenate([
        session.run(
            ["action"],
            {"obs": sample.numpy()[None, :]},
        )[0]
        for sample in samples
    ], axis=0)

    error = np.abs(expected - actual)

    report = {
        "input_shape": [1, 466],
        "output_shape": [1, 29],
        "samples": len(samples),
        "opset": 17,
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "passed": bool(
            np.isfinite(actual).all()
            and error.max() < 1e-5
        ),
        "actor_observation_normalization": False,
        "sha256": sha256_file(policy),
    }

    (exported / "onnx_parity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n"
    )

    if not report["passed"]:
        raise RuntimeError("Recovery ONNX parity failed")

    samples.numpy().astype("<f4").tofile(
        exported / "parity_input.f32"
    )

    expected.astype("<f4").tofile(
        exported / "parity_expected.f32"
    )

    config = build_deployment_config(root)
    config["policy_sha256"] = report["sha256"]

    (params / "deploy.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    return report
