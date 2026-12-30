import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from prun.complete import Files, Prefix
from prun.run import PrunFishComplete, PrunZshComplete, app
from typer.main import get_command


@pytest.mark.parametrize("shell", [PrunFishComplete, PrunZshComplete])
def test_completion_context(shell) -> None:
    completion = shell(get_command(app), {}, "prun", "_PRUN_COMPLETE")

    def candidates(*args: str) -> list[str]:
        return [item.value for item in completion.get_completions(list(args[:-1]), args[-1])]

    assert candidates("workspace", "list", "--o") == ["--on"]
    assert candidates("status", "--o") == ["--on"]
    assert "--workspace" not in candidates("status", "--")
    assert "status" not in candidates("-b", "")
    assert candidates("cargo", "--o") == ["--on"]
    assert candidates("cp", "--us") == ["--user"]
    assert "--no-workspace" not in candidates("workspace", "--")
    assert "--workspace" not in candidates("--no-workspace", "cp", "--")
    assert "cargo" not in candidates("--background", "")
    assert candidates("cargo", "--start") == ["--start-timeout"]
    assert candidates("workspace", "list", "--no-s") == ["--no-start-timeout"]
    assert "--start-timeout" not in candidates("--background", "--")
    assert "--start-timeout" not in candidates("cp", "--no-start-timeout", "--")
    assert not {"--background", "-b", "--no-start-timeout"}.intersection(candidates("--start-timeout", "30", "--"))
    assert "--" in candidates("--on", "pool/host", "cargo", "")
    assert "--on" not in candidates("--on", "pool/host", "cargo", "")
    for local in (candidates("cp", "../out"), candidates("cp", "remote:file", "../out")):
        assert local == ["../out"] and isinstance(local[0], Files)
    remote = candidates("cp", "local", "rem")
    assert remote == ["remote:"] and isinstance(remote[0], Prefix)
    assert candidates("--no-workspace", "cp", "local", "rem") == ["remote:/"]


@pytest.fixture
def shell_env(tmp_path: Path) -> dict[str, str]:
    # Exercise the real Typer entry point in a separate process without querying Prefect.
    prun = tmp_path / "prun"
    prun.write_text(
        f"#!{sys.executable}\n"
        "from types import SimpleNamespace\n"
        "import prun\n"
        "prun.fleet = SimpleNamespace(queues=lambda pool: {'host-one', 'host-two'}, "
        "registered_queues=lambda pool: ['host-one', 'host-two', 'paused'])\n"
        "from prun.run import app\n"
        "app()\n"
    )
    prun.chmod(0o755)
    return {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path)}


@pytest.mark.skipif(not shutil.which("fish"), reason="Fish unavailable")
def test_fish(shell_env: dict[str, str], tmp_path: Path) -> None:
    (tmp_path / "input file").touch()
    (tmp_path / "sub").mkdir()
    script = Path(__file__).parents[1] / "src/completion.fish"
    result = subprocess.run(
        [
            "fish",
            "--no-config",
            "-c",
            """
            source $argv[1]
            complete -c cargo -f -a probe
            for line in 'prun cp --on=pool/host-o' 'prun cp remote:file ../inp' 'prun status pool/pau' \\
                        'prun cargo --start-timeout 10 -- pr' 'prun --no-start-timeout -- cargo pr'
                complete -C "$line"
            end
        """,
            str(script),
        ],
        cwd=tmp_path / "sub",
        env=shell_env,
        check=True,
        capture_output=True,
        text=True,
    )
    candidates = [line.partition("\t")[0] for line in result.stdout.splitlines()]
    assert candidates == ["--on=pool/host-one", "../input file", "pool/paused", "probe", "probe"]


@pytest.mark.skipif(not shutil.which("zsh"), reason="Zsh unavailable")
def test_zsh(shell_env: dict[str, str]) -> None:
    script = Path(__file__).parents[1] / "src/completion.zsh"
    result = subprocess.run(
        [
            "zsh",
            "-fc",
            """
            compdef() { :; }
            _normal() { print -r -- "$CURRENT" "$words[@]"; }
            _files() { print files; }
            compadd() { print -r -- "$values[@]"; }
            source "$1"
            for line in 'prun cargo --on=pool/host-o' 'prun cp remote:file ../inp' 'prun status pool/* !pool/pau' \\
                        'prun cargo --no-start-timeout -e X=1 -- test --noc' \\
                        'prun --start-timeout=7 -- X=1 cargo test --noc'; do
                words=(${=line})
                CURRENT=$#words
                _prun
            done
        """,
            "zsh",
            str(script),
        ],
        env=shell_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == [
        "--on=pool/host-one",
        "files",
        "!pool/paused",
        "3 cargo test --noc",
        "3 cargo test --noc",
    ]
