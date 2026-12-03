"""Joaquin 2026-12-04 ('How are you still having wrong config path errors'): job_step_profile.sh ended COMPLETED with all
16 runs failed. A job script that loops over runs exits nonzero when any run fails (python stubbed to always fail)."""
import os, subprocess, pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = [("job_step_profile.sh", [], {}), ("job_eval_delta_seeds.sh", ["L", "0", "1"], {}), ("job_fixed_hp_old.sh", ["P"], {}),
         ("job_seed_2to2.sh", ["P", "1"], {}), ("job_factorised_2to5_net_v3.sh", [], {"ARMS": "a b"}),
         ("job_lowd_ft.sh", ["m1 m2", "p"], {}), ("job_mem_profile.sh", ["--out", "o"], {"MEMPROF_NPROCS": "1:2"})]


@pytest.mark.parametrize("script,args,env", CASES)
def test_failing_runs_fail_the_job(tmp_path, script, args, env):
    (tmp_path / "sites").mkdir(); (tmp_path / "bin").mkdir()
    (tmp_path / "sites" / "activate.sh").write_text('export PROJECT_DIR=%s SCRATCH=%s DATA_DIR=%s\n' % ((tmp_path,) * 3))
    (tmp_path / "bin" / "python").write_text("#!/bin/bash\nexit 1\n"); (tmp_path / "bin" / "python").chmod(0o755)
    e = dict(os.environ, CCORCH_PROJECT_DIR=str(tmp_path), PATH="%s/bin:%s" % (tmp_path, os.environ["PATH"]), **env)
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", script)] + args, env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0, r.stdout[-500:] + r.stderr[-500:]
