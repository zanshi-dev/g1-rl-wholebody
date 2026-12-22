"""Keep Isaac Sim shutdown from taking ownership of the CLI exit status."""

import os
import subprocess
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path

_COMPLETION_ENV = "_G1_ISAAC_COMPLETION_FILE"
_worker_completion = None


def run_supervised(main):
    global _worker_completion
    marker = os.environ.pop(_COMPLETION_ENV, None)
    if marker is not None:
        _worker_completion = Path(marker)
        try:
            main()
            _worker_completion.touch(exist_ok=True)
            return 0
        finally:
            _worker_completion = None

    # 每次启动使用独占完成标记，旧日志或 Kit 的退出码 0 不能算作成功。
    with tempfile.TemporaryDirectory(prefix="g1-isaac-") as directory:
        completion = Path(directory) / "complete"
        child_env = {**os.environ, _COMPLETION_ENV: str(completion)}
        result = subprocess.run([sys.executable, "-u", "-X", "faulthandler", *sys.argv], env=child_env, check=False)
        if result.returncode < 0:
            return 128 - result.returncode
        if result.returncode:
            return result.returncode
        if not completion.is_file():
            print("Isaac Sim worker exited with status 0 before completion.", file=sys.stderr, flush=True)
            return 1
        return 0


def parse_args(parser):
    try:
        return parser.parse_args()
    except SystemExit as exc:
        if exc.code != 0:
            raise
        return None  # argparse --help 正常结束，无需启动 Kit。


@contextmanager
def isaac_session(args):
    from isaaclab.app import AppLauncher

    callbacks = []
    failed = False
    try:
        app = AppLauncher(args, fast_shutdown=True).app
        callbacks.append(app.close)
        yield callbacks.append
    except BaseException:
        failed = True
        # 清理或 Kit 原生退出前写出完整错误栈。
        traceback.print_exc()
        raise
    finally:
        cleanup_error = None
        for index in reversed(range(len(callbacks))):
            close = callbacks[index]
            try:
                if index == 0:
                    if not failed and cleanup_error is None:
                        print("ISAAC WORK COMPLETED; closing Kit", flush=True)
                        if _worker_completion is not None:
                            _worker_completion.touch(exist_ok=False)
                    else:
                        print("ISAAC WORK FAILED; closing Kit", flush=True)
                close()
            except BaseException as exc:
                if index == 0 and _worker_completion is not None:
                    _worker_completion.unlink(missing_ok=True)
                print("Error while closing the Isaac Sim session:", file=sys.stderr, flush=True)
                traceback.print_exc()
                if cleanup_error is None:
                    cleanup_error = exc
        if not failed and cleanup_error is not None:
            raise cleanup_error
