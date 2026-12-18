"""The groups of the retired setup scenarios (.claude/hooks/retired/tests/test_setup_scenarios.py) that test live code:
the claims verifier and the git hooks (claims, added_only), git_verify_guard's bypasses (git_bypass), the
near-duplicate commit check (duplicate_check) and the command parsing (parsing). Its other groups test plan_check and
plan.py, retired by design 2026-12 C10 and H12 (commit_retry is plan.py's commit retry; duplicate_check's step-prompt
case is plan.py's, skipped here).
    .venv-cpu/bin/python -m pytest tests/test_commit_checks.py -q"""
import importlib.util, os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "setup_scenarios", os.path.join(ROOT, ".claude", "hooks", "retired", "tests", "test_setup_scenarios.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
PLAN_CASES = ("the step prompt carries",)          # plan.py's step prompt, retired (design H12)
_scenario = S.scenario
S.scenario = lambda name, ok, detail="": None if name.startswith(PLAN_CASES) else _scenario(name, ok, detail)


@pytest.mark.parametrize("group", ["claims", "added_only", "git_bypass", "duplicate_check", "parsing"])
def test_group(group):
    n = len(S.RESULTS)
    getattr(S, group)()
    assert S.RESULTS[n:] and all(S.RESULTS[n:])
