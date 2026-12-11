"""`python -m vision_guard <command> --help` starts for every command (refactor only)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from vision_guard.__main__ import COMMANDS

PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _run(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(PACKAGE_DIR)}
    return subprocess.run(
        [sys.executable, "-m", "vision_guard", *args], capture_output=True, text=True, env=env, timeout=300, check=False
    )


def test_usage_lists_every_command():
    result = _run()
    assert result.returncode == 0
    for name in COMMANDS:
        assert name in result.stdout


def test_unknown_command_fails():
    result = _run("nope")
    assert result.returncode == 2 and "unknown command: nope" in result.stderr


@pytest.mark.parametrize("command", list(COMMANDS))
def test_command_help(command):
    result = _run(command, "--help")
    assert result.returncode == 0, result.stderr
    assert f"usage: vision_guard {command}" in result.stdout
