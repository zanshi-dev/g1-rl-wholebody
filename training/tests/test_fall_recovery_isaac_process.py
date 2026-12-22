"""CPU regression tests for recovery Isaac process supervision."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]

WORKER_SOURCE = """
import os
import sys
import signal
import resource

from types import SimpleNamespace

from g1_wholebody.fall_recovery.isaac_process import (
    isaac_session,
    run_supervised,
)

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

mode = os.environ["RECOVERY_H2_TEST"]


class FakeLauncher:

    def __init__(self, args, *, fast_shutdown):

        assert fast_shutdown is True

        if mode == "early_exit":
            os._exit(0)

        self.app = SimpleNamespace(close=self.close)

    def close(self):

        if mode == "segfault":
            os.kill(os.getpid(), signal.SIGSEGV)

        if mode in ("success", "failure"):
            os._exit(0)


sys.modules["isaaclab.app"] = SimpleNamespace(
    AppLauncher=FakeLauncher
)


def main():

    with isaac_session(SimpleNamespace()):

        if mode == "failure":
            raise RuntimeError("Intentional test failure")


raise SystemExit(run_supervised(main))
"""


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("success", 0),
        ("failure", 1),
        ("early_exit", 1),
        ("segfault", 139),
    ],
)
def test_recovery_isaac_process(tmp_path, mode, expected):

    worker = tmp_path / "worker.py"
    worker.write_text(WORKER_SOURCE)

    env = os.environ.copy()

    env.pop("_G1_ISAAC_COMPLETION_FILE", None)

    env["RECOVERY_H2_TEST"] = mode

    env["PYTHONPATH"] = str(ROOT / "training")

    result = subprocess.run(
        [sys.executable, str(worker)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert result.returncode == expected, (
        result.stdout,
        result.stderr,
    )

    if mode in ("failure", "early_exit"):

        assert "before completion" in result.stderr

    if mode == "failure":

        assert "Intentional test failure" in result.stderr

    if mode in ("success", "segfault"):

        assert "ISAAC WORK COMPLETED" in result.stdout
