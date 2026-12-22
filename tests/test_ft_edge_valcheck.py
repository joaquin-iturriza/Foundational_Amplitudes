"""ft_edge step 22 revision 10 (analysis/ft_edge/step22_design.txt): on tiny real runs trained here on CPU (the synthetic
pool syn_00000, muP LLoCa, HETEROSC with its sigma stage), one per arm type (scratch S, scratch at the parent's
standardization SP, linear-probe fine-tune LP, fine-tune with the parent's head C):
  F2  the probe's restore (build, probe_init, restore) and the outputs-only read's (build, the checkpoint's model) give
      exactly the same model state, every tensor and buffer (torch.equal, no tolerance);
  F1  trajectory.val_check on the run's best checkpoint agrees with the run's own result json (val mu-MSE at best_step)
      within F1b's float32 tolerance;
  F5  the positive control: the linear probe re-run on the loaded weights (the class fixed at 3753205c0) fails F1;
and F1b's tolerance is finite at z = 0. Needs the laptop's synthetic pools (skipped without them); ~2 min."""
import glob, json, os, subprocess, sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis", "ft_edge"))
import trajectory as TJ  # noqa: E402

POOL = os.path.join(os.path.expanduser("~"), "datasets", "syn_00000_25-1000GeV_train_smix_amplitudes.npy")
BASE = ["data.source=recipes", "data.require_cache=true", "model=lloca", "data.train_subsample=512",
        "data.eval_subsample=256", "training.iterations=20", "training.validate_every_n_steps=10", "training.batchsize=64",
        "evaluation.batchsize=64", "training.loss=HETEROSC", "model.net.num_blocks=1", "model.net.num_heads=2",
        "model.net.hidden_channels_mlp=16", "training.save_model_at_steps=[10]", "training.heterosc_sigma_stage_steps=5",
        "training.num_workers=0", "seed=1", "data.target_physics_orders=false", "data.offshell_per_event=true"]


def _train(tmp, name, extra):
    d = os.path.join(tmp, name)
    rec = os.path.join(tmp, "one.yaml")
    if not os.path.exists(rec):
        open(rec, "w").write("sampling: {mode: mixture}\nprocesses:\n- name: syn_00000\n  sqrts: [25, 1000]\n"
                             "  n_train: 20000\n  n_val: 2000\n  n_test: 2000\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), f"data.processes_file={rec}", f"run_dir={d}",
                        f"training.result_path={d}/result.json", *BASE, *extra], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return d


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    if not os.path.exists(POOL):
        pytest.skip(f"no synthetic pool {POOL}")
    tmp = str(tmp_path_factory.mktemp("valcheck"))
    S = _train(tmp, "S", [])
    parent = glob.glob(os.path.join(S, "models", "model_run0_best.pt*"))[0]
    ft = [f"fine_tune.pretrained_path={parent}", "fine_tune.target_stats=parent_shared", "fine_tune.offshell_stats=parent"]
    return {"S": S, "SP": _train(tmp, "SP", [f"data.target_stats_from={S}"]),
            "LP": _train(tmp, "LP", ft + ["fine_tune.linear_probe=true"]), "C": _train(tmp, "C", ft)}


@pytest.mark.parametrize("arm", ["S", "SP", "LP", "C"])
def test_f2_probe_and_outputs_restore_equal(runs, arm, tmp_path):
    rd = runs[arm]
    ck = glob.glob(os.path.join(rd, "models", "model_run0_step10.pt*"))[0]
    P, cfgP, _ = TJ.build(rd, str(tmp_path / "p"))
    TJ.probe_init(P, cfgP)
    TJ.restore(P, TJ.load(ck))
    O, _, _ = TJ.build(rd, str(tmp_path / "o"))
    O.model.load_state_dict(TJ.load(ck)["model"])
    a, b = P.model.state_dict(), O.model.state_dict()
    assert a.keys() == b.keys()
    bad = [k for k in a if not torch.equal(a[k].cpu(), b[k].cpu())]
    assert not bad, f"{arm}: tensors differ {bad[:5]}"


@pytest.mark.parametrize("arm", ["S", "SP", "LP", "C"])
def test_f1_rebuild_agrees_with_its_result(runs, arm, tmp_path):
    row = TJ.val_check(runs[arm], str(tmp_path / f"{arm}.json"))
    assert row["agree"], row
    assert row["n_val"] == 256 and json.load(open(tmp_path / f"{arm}.json"))["agree"]


def test_f5_linear_probe_rerun_fails_f1(runs, tmp_path):
    from fine_tune import linear_probe_head
    row = TJ.val_check(runs["LP"], str(tmp_path / "LP_inj.json"), inject=linear_probe_head)
    assert row["injected"] and not row["agree"], row
    assert row["abs_diff"] > 100 * row["tol"], row   # the class is far above float32's step, not at its edge


def test_f1b_tolerance_at_zero():
    z, y = np.array([0.0, 0.3, -2.5]), np.array([0.1, 0.3, -2.0])
    t = TJ.f1_tol(z, y, 1e-4)
    d = np.array([0.0, 4 * 2.0 ** -24 * 2.0 ** -2, 4 * 2.0 ** -24 * 2.0])   # 2^floor(log2|z|): 0.3 -> 2^-2, 2.5 -> 2^1
    want = np.mean(2 * np.abs(z - y) * d + d ** 2) + 1e-10
    assert np.isfinite(t) and np.isclose(t, want, rtol=1e-6, atol=1e-30)


def test_f1_continuation_read_dir(runs, tmp_path):
    """a continuation's read/ dir (cont_run.keep_and_read: the config and the step checkpoints only) takes the
    continuation's own best and result.json one level up (FA-ccin2p3-b921ee43: read/models held no best); repeats agree"""
    import shutil
    new = tmp_path / "trial_1"
    shutil.copytree(runs["S"], new, symlinks=True)
    (new / "read" / "models").mkdir(parents=True)
    shutil.copyfile(new / "config.yaml", new / "read" / "config.yaml")
    for f in glob.glob(str(new / "models" / "*_step*")):
        shutil.copy(f, new / "read" / "models")
    row = TJ.val_check(str(new / "read"), str(tmp_path / "r.json"), repeat=2)
    assert row["agree"] and row["promoted"] and row["result_json"] == str(new / "result.json"), row
    assert row["best_file"].startswith(str(new / "models")) and len(set(row["val_mse_repeats"])) == 1, row


def test_pred_ok():
    """revision 11: the stored value as one more draw of 10 repeats (t 4.78), plus the float32 tolerance"""
    reps = [1.0 + 0.001 * k for k in range(10)]   # mean 1.0045, sd 0.0030277
    w = TJ.T_999_9 * float(np.std(reps, ddof=1)) * 1.1 ** 0.5
    assert TJ.pred_ok(1.0045 + 0.99 * w, reps, 0.0)[0] and not TJ.pred_ok(1.0045 + 1.01 * w, reps, 0.0)[0]
    assert TJ.pred_ok(2.0, [1.0] * 10, 1.0)[0] and not TJ.pred_ok(2.0, [1.0] * 10, 0.5)[0]   # sd 0: the tol alone
    with pytest.raises(AssertionError):
        TJ.pred_ok(1.0, [1.0] * 3, 0.0)


def test_outputs_only_repeats(runs, tmp_path):
    """revision 11 F3': --outputs-only --repeat 10 reads each step 10 times and tests the stored med_r against them"""
    import argparse, shutil
    rd = tmp_path / "S"
    shutil.copytree(runs["S"], rd, symlinks=True)
    TJ.outputs_only(argparse.Namespace(repeat=1), str(rd), str(tmp_path / "o1.json"))
    one = json.load(open(tmp_path / "o1.json"))["steps"]
    json.dump({"steps": [{"step": r["step"], "val": {"med_r": r["med_r"]}} for r in one]}, open(rd / "trajectory.json", "w"))
    TJ.outputs_only(argparse.Namespace(repeat=10), str(rd), str(tmp_path / "o10.json"))
    rows = [r for r in json.load(open(tmp_path / "o10.json"))["steps"] if r["step"]]
    assert rows and all(len(r["med_r_repeats"]) == 10 and r["agree_r11"] for r in rows), rows


def test_deterministic_flag(runs, tmp_path):
    """--deterministic (revision 11's other source): the val check runs with deterministic kernels and says so"""
    o = tmp_path / "det.json"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "ft_edge", "trajectory.py"), runs["S"], "--val-check",
                        "--repeat", "3", "--deterministic", "--out", str(o)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    row = json.load(open(o))
    assert row["deterministic"] and isinstance(row["nondeterministic_ops"], list) and len(set(row["val_mse_repeats"])) == 1, row


def test_r11_val_check_and_positive_control(runs, tmp_path):
    """revision 11 F1': 10 repeats agree with the record, the hashed-frame repeats are recorded; F5's injected class
    still fails F1' (last in the module: deterministic_frame_noise patches lloca for the process)"""
    from fine_tune import linear_probe_head
    bad = TJ.val_check(runs["LP"], str(tmp_path / "inj.json"), inject=linear_probe_head, repeat=10)
    assert bad["agree_r11"] is False, bad
    row = TJ.val_check(runs["S"], str(tmp_path / "S.json"), repeat=10, hash_frames=True)
    assert row["agree_r11"] and len(row["val_mse_repeats"]) == 10 and len(row["val_mse_hashed"]) == 3, row
    assert row["hashed_spread_over_tol"] <= 1, row
    assert set(row["frame_reg_per_val"]) == {"lightlike", "coplanar", "collinear"}, row


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
