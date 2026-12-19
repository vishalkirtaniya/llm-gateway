"""Lets pytest run the older script-style tests: each must exit with code 0."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
from tests.conftest import script_style

SCRIPTS = [p.stem for p in script_style()]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script(name):
    done = subprocess.run(
        [sys.executable, "-m", f"tests.{name}"], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
