"""kit_zoom kept: log-MSE per KIT stratum of a collected arm against kept evaluate.py scores."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_kept(tmp_path):
    coll = {"ee_tt_virt_finite": {"bulk": {"ft": [{"mse": 4e-7}]},
                                  "strata": {"threshold_beta_0.0001_0.001": {"ft": [{"mse": 8.0}]}}}}
    ref = {"runs": {"hp": {"strata": {"bulk_test/bulk/log10_abs_virt_finite": {"logmse": 2e-8},
                                      "hard_test/threshold_beta_0.0001_0.001/log10_abs_virt_finite": {"logmse": 4.0}}}}}
    (tmp_path / "c.json").write_text(json.dumps(coll)); (tmp_path / "r.json").write_text(json.dumps(ref))
    p = subprocess.run([sys.executable, str(ROOT / "tools/kit_zoom.py"), "kept", "--arm", f"{tmp_path}/c.json#ft",
                        "--ref", f"{tmp_path}/r.json#hp"], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.split("KEPT ", 1)[1])
    assert abs(out["bulk"]["R"] - 20) < 1e-9 and abs(out["threshold_beta_0.0001_0.001"]["R"] - 2) < 1e-9


def test_kept_seed_median(tmp_path):
    """an arm of three seeds is read at their median, never its first run (repo-reviewer 2026-12-07)"""
    coll = {"ee_tt_virt_finite": {"bulk": {"ft": [{"mse": 9e-7}, {"mse": 4e-7}, {"mse": 1e-7}]},
                                  "strata": {"threshold_beta_0.0001_0.001": {"ft": [{"mse": 1.0}, {"mse": 8.0}, {"mse": 9.0}]}}}}
    ref = {"runs": {"hp": {"strata": {"bulk_test/bulk/log10_abs_virt_finite": {"logmse": 2e-8},
                                      "hard_test/threshold_beta_0.0001_0.001/log10_abs_virt_finite": {"logmse": 4.0}}}}}
    (tmp_path / "c.json").write_text(json.dumps(coll)); (tmp_path / "r.json").write_text(json.dumps(ref))
    p = subprocess.run([sys.executable, str(ROOT / "tools/kit_zoom.py"), "kept", "--arm", f"{tmp_path}/c.json#ft",
                        "--ref", f"{tmp_path}/r.json#hp"], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.split("KEPT ", 1)[1])
    assert abs(out["bulk"]["R"] - 20) < 1e-9 and abs(out["threshold_beta_0.0001_0.001"]["R"] - 2) < 1e-9
