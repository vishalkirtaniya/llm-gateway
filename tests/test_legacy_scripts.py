"""Lets pytest run the older script-style tests: each must exit with code 0."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NATIVE = {"test_legacy_scripts", "test_advanced_rag"}
SCRIPTS = sorted(p.stem for p in ROOT.glob("tests/test_*.py") if p.stem not in NATIVE)


@pytest.mark.parametrize("name", SCRIPTS)
def test_script(name):
    done = subprocess.run(
        [sys.executable, "-m", f"tests.{name}"], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
