"""Older tests are scripts (no test_ functions) that run their checks on import. pytest must not import them
directly; tests/test_legacy_scripts.py runs each one in its own process instead."""

from pathlib import Path

HERE = Path(__file__).parent


def script_style():
    return sorted(p for p in HERE.glob("test_*.py") if "def test_" not in p.read_text(encoding="utf-8"))


collect_ignore = [p.name for p in script_style()]
