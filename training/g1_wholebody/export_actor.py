"""Export deterministic, deployable actor to ONNX."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort


def export_actor(
    policy,
    output_dir,
    num_samples=128,
    tolerance=1e-5,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    actor = copy.deepcopy(
        policy.actor
    ).cpu().eval()

    layers = [
        m for m in actor.modules()
        if isinstance(m, torch.nn.Linear)
    ]

    if not layers:
        raise RuntimeError("No Linear layers in actor")

    if layers[0].in_features != 273:
        raise RuntimeError("Actor input must be 273")

    if layers[-1].out_features != 29:
        raise RuntimeError("Actor output must be 29")

    dummy = torch.zeros(
        1, 273, dtype=torch.float32
    )

    onnx_path = output_dir / "policy.onnx"

    with torch.inference_mode():
        torch.onnx.export(
            actor,
            dummy,
            str(onnx_path),
            input_names=["obs"],
            output_names=["actions"],
            opset_version=17,
            dynamo=False,
        )

    onnx.checker.check_model(
        onnx.load(str(onnx_path))
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    assert session.get_inputs()[0].shape == [1, 273]
    assert session.get_outputs()[0].shape == [1, 29]

    generator = torch.Generator().manual_seed(42)

    inputs = torch.randn(
        num_samples,
        273,
        generator=generator,
    )

    # Include zero input as a deterministic boundary case.
    inputs[0].zero_()

    with torch.inference_mode():
        expected = actor(inputs).numpy()

    actual = np.concatenate([
        session.run(
            ["actions"],
            {"obs": x[None].numpy()},
        )[0]
        for x in inputs
    ], axis=0)

    assert np.isfinite(expected).all()
    assert np.isfinite(actual).all()

    error = np.abs(expected - actual)

    report = {
        "input_shape": [1, 273],
        "output_shape": [1, 29],
        "samples": num_samples,
        "opset": 17,

        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),

        "passed": bool(
            error.max() <= tolerance
        ),

        "actor_observation_normalization": False,

        "sha256": hashlib.file_digest(
            onnx_path.open("rb"),
            "sha256",
        ).hexdigest(),
    }

    inputs.numpy().astype(
        np.float32
    ).tofile(output_dir / "parity_input.f32")

    expected.astype(
        np.float32
    ).tofile(output_dir / "parity_expected.f32")

    (output_dir / "onnx_parity.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    if not report["passed"]:
        raise RuntimeError("ONNX parity failed")

    return onnx_path
