"""Cargo runs this module once per executable, in the package's working directory."""

import json
import os
import subprocess
import sys
from pathlib import Path


def cargo(
    host: str, user: str, workspace: str | None, env: list[str], args: list[str], *, start_timeout: int | None
) -> int:
    # Use Cargo's array form to preserve spaces and avoid a shell. The override
    # applies to this invocation only, including an explicit --target.
    runner = [sys.executable, "-m", "prun.cargo", host, user, workspace or "", str(start_timeout or "")]
    config = 'target."cfg(all())".runner=' + json.dumps(runner, ensure_ascii=False)
    return subprocess.call(["cargo", "--config", config, *args], env={**os.environ, "PRUN_CARGO_ENV": json.dumps(env)})


def main() -> int:
    from prun.flow import run_binary

    host, user, workspace, timeout, binary, *args = sys.argv[1:]
    env = json.loads(os.environ["PRUN_CARGO_ENV"])
    if "RUST_TEST_THREADS" in os.environ:
        env.insert(0, f"RUST_TEST_THREADS={os.environ['RUST_TEST_THREADS']}")
    return run_binary(
        host, user, workspace or None, Path(binary), args, env, start_timeout=int(timeout) if timeout else None
    )


if __name__ == "__main__":
    sys.exit(main())
