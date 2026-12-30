import json
from pathlib import Path
from unittest.mock import patch

import pytest
from prun import cargo, fleet
from prun.run import app
from typer.testing import CliRunner


def test_cargo_arguments() -> None:
    args = ["test", "--workspace", "--lib", "--", "--nocapture", "a b"]
    with patch.object(fleet, "queues", return_value={"q"}), patch.object(cargo, "cargo", return_value=17) as run:
        result = CliRunner().invoke(
            app,
            [
                "--on",
                "p/q",
                "--user",
                "me",
                "--no-workspace",
                "cargo",
                "--start-timeout",
                "30",
                "-e",
                "X=1 2",
                "--",
                *args,
            ],
        )
    assert result.exit_code == 17
    run.assert_called_once_with("p/q", "me", None, ["X=1 2"], args, start_timeout=30)


def test_remote_cargo_command() -> None:
    with patch.object(fleet, "queues", return_value={"q"}), patch("prun.flow.run", return_value=0) as run:
        result = CliRunner().invoke(app, ["--on", "p/q", "--", "cargo", "test", "--workspace"])
    assert result.exit_code == 0
    assert run.call_args.args[1] == ["cargo", "test", "--workspace"]


def test_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Exercise real Cargo and Python argument handling, stopping at the Prefect submission.
    package = tmp_path / "prun"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "cargo.py").symlink_to(cargo.__file__)
    (package / "flow.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def run_binary(host, user, workspace, binary, args, env, *, start_timeout):\n"
        "    assert binary.is_file()\n"
        '    Path("runner.json").write_text(json.dumps([host, user, workspace, args, env, start_timeout]))\n'
        "    return 0\n"
    )
    project = tmp_path / "cargo project"
    project.mkdir()
    (project / "Cargo.toml").write_text('[package]\nname="probe"\nversion="0.0.0"\nedition="2024"\n')
    (project / "src").mkdir()
    (project / "src/main.rs").write_text("fn main() { panic!() }\n#[test] fn probe() { panic!() }")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "target"))
    monkeypatch.setenv("RUST_TEST_THREADS", "1")
    for command, timeout in [("run", 60), ("test", None), ("bench", 30)]:
        args = [command, "--offline", "--", "one two", "--help"]
        assert cargo.cargo("p/q", "me", "my repo", ["X=a b"], args, start_timeout=timeout) == 0
        expected = ["one two", "--help"] + (["--bench"] if command == "bench" else [])
        record = project / "runner.json"
        assert json.loads(record.read_text()) == [
            "p/q",
            "me",
            "my repo",
            expected,
            ["RUST_TEST_THREADS=1", "X=a b"],
            timeout,
        ]
        record.unlink()
