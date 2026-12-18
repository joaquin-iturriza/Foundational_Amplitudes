"""tools/delete_debris.py on a fake SCRATCH and checkout (cc_disk, D550): deletes only the named smokes, format-2 memmap
keys no live job names, and old scratch run dirs; keeps logs, results, new scratch dirs and format-3 keys; skips a class
listed over 2x its expected size."""
import os, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "delete_debris.py")


def _tree(t):
    s, p, b = (os.path.join(t, x) for x in ("s", "p", "bin"))
    for d in ("amp_mmap_cache/oldkey", "amp_mmap_cache/newkey/d1", "amp_mmap_cache/v3key/d1", "zz_v3_smoke_Q_62382593", "zeroshot_old1",
              "zeroshot_new1", "zz_catft"):
        os.makedirs(os.path.join(s, d))
    os.makedirs(p); os.makedirs(b)
    open(os.path.join(s, "amp_mmap_cache/oldkey/meta.json"), "w").write('{"version": 2}')
    open(os.path.join(s, "amp_mmap_cache/newkey/d1/meta.json"), "w").write('{"key_doc": {"format": 4}}')
    open(os.path.join(s, "amp_mmap_cache/v3key/d1/meta.json"), "w").write('{"key_doc": {"format": 3}}')
    open(os.path.join(s, "zz_v3_smoke_Q_62382593/f"), "wb").write(b"\0" * 1000)
    open(os.path.join(s, "zz_v3_smoke_Q_62382593.recipe.yaml"), "w").write("x")
    open(os.path.join(s, "zeroshot_old1/a"), "wb").write(b"\0" * 500)
    old = time.time() - 5 * 86400
    os.utime(os.path.join(s, "zeroshot_old1"), (old, old))
    log = os.path.join(p, "catalog_ft_11111111.out")      # only an end-of-run metric line: evidence, never deleted
    open(log, "w").write("[2026-11-01 00:00:00] MSE (prepd) val_ee_uu ee_uu: 0.01\n")
    os.utime(log, (old - 20 * 86400, old - 20 * 86400))
    for n, body in (("squeue", ""), ("scontrol", "echo StdOut=/nonexistent")):
        f = os.path.join(b, n)
        open(f, "w").write("#!/bin/sh\n%s\n" % body)
        os.chmod(f, 0o755)
    return s, p, b


def holds_env(studies, blob=None, age_h=0.0, holds=()):
    """CCORCH_HOLDS as `site` passes it (design H11), its blob that of `studies` unless given"""
    import hashlib, json
    b = open(studies, "rb").read()
    return json.dumps({"ts": time.time() - age_h * 3600, "holds": [list(h) for h in holds],
                       "studies_blob": blob or hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()})


def _run(s, p, b, *args, blob=None, check=True):
    st = os.path.join(s, "..", "STUDIES.md")       # a section-less STUDIES.md unless the test wrote one
    if not os.path.exists(st):
        open(st, "w").write("# Studies\n")
    env = dict(os.environ, SCRATCH=s, PROJECT_DIR=p, PATH=b + os.pathsep + os.environ["PATH"], USER="x",
               CCORCH_HOLDS=holds_env(st, blob))
    r = subprocess.run([sys.executable, TOOL, "--manifest", os.path.join(s, "..", "m.tsv"), "--studies", st, *args],
                       env=env, capture_output=True, text=True, check=check)
    return r.stdout if check else r


def test_deletes_only_debris():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        out = _run(s, p, b)
        assert "DEBRIS_DONE" in out
        left = {os.path.relpath(os.path.join(d, x), t) for d, ds, fs in os.walk(t) for x in ds + fs}
        for gone in ("s/zz_v3_smoke_Q_62382593", "s/zz_v3_smoke_Q_62382593.recipe.yaml", "s/amp_mmap_cache/oldkey",
                     "s/amp_mmap_cache/v3key", "s/zeroshot_old1"):
            assert gone not in left, gone
        for kept in ("p/catalog_ft_11111111.out", "s/zeroshot_new1", "s/zz_catft", "s/amp_mmap_cache/newkey/d1/meta.json"):
            assert kept in left, kept


def test_class_over_twice_expected_is_skipped():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        out = _run(s, p, b, "--expect-gib", "smoke=1e-9,mmap=4.8,scratch=2.2")
        assert "SKIPPED smoke" in out
        assert os.path.exists(os.path.join(s, "zz_v3_smoke_Q_62382593"))
        assert not os.path.exists(os.path.join(s, "zeroshot_old1"))


def test_smoke_models_old_unnamed_only():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        old = time.time() - 5 * 86400
        runs = os.path.join(p, "runs", "zz_smoke")
        z = "zz_smoke" + "_"          # built here: a literal run name in this tracked file would count as named in the repo
        for n in (z + "old_1", z + "new_2", "zz_smoke_sweep_config_llmcmp_a_adamw_const_64771325"):
            os.makedirs(os.path.join(runs, n, "models"))
            for f in ("config.yaml", "out_0.log", "models/model_run0.pt", "best.ckpt"):
                open(os.path.join(runs, n, f), "wb").write(b"\0" * 100)
            if n != "zz_smoke_new_2":                    # the new one keeps today's mtimes
                for d, _, fs in os.walk(os.path.join(runs, n)):
                    for f in fs:
                        os.utime(os.path.join(d, f), (old, old))
        out = _run(s, p, b)
        assert "deleted smoke_models: 2 entries" in out, out
        o = os.path.join(runs, z + "old_1")
        assert not os.path.exists(os.path.join(o, "models/model_run0.pt")) and not os.path.exists(os.path.join(o, "best.ckpt"))
        assert os.path.exists(os.path.join(o, "config.yaml")) and os.path.exists(os.path.join(o, "out_0.log"))
        for n in (z + "new_2", "zz_smoke_sweep_config_llmcmp_a_adamw_const_64771325"):   # recent; named in the repo
            assert os.path.exists(os.path.join(runs, n, "models/model_run0.pt")), n


if __name__ == "__main__":
    test_deletes_only_debris(); test_class_over_twice_expected_is_skipped(); test_smoke_models_old_unnamed_only(); print("ok")


def _preds(t, s, b, live=True):
    old = time.time() - 10 * 86400
    for n in ("zz_v4_short_armold/EE4/arm.prev_1", "zz_v4_short_armnamed/H2", "zz_v4_short_armdone/H2",
              "zz_v4_long_best_livejob/H2", "zz_v4_short_armnew/H2", "zz_v4_signext", "zz_v4_short_armnamed_seed2/H2",
              "zz_v4_short_armhist/H2", "zz_v4_short_armhandoff/H2"):
        d = os.path.join(s, n)
        os.makedirs(d)
        f = os.path.join(d, "p.npz")
        open(f, "wb").write(b"\0" * 100)
        if "armnew" not in n:
            os.utime(f, (old, old))
            x = d
            while x != s:
                os.utime(x, (old, old))
                x = os.path.dirname(x)
    plan = os.path.join(t, "plan.yaml")
    open(plan, "w").write("entries:\n- id: a\n  status: held\n  next: {1: 'read runs/catalog_v4_short/armnamed; delete zz_v4_short_* and zz_v4_* when stale'}\n"
                          "  findings: ['armhist trained; its run read once']\n"
                          "  handoff: {state: 'read armhandoff preds after the release'}\n"
                          "- id: b\n  status: done\n  next: {1: 'zz_v4_short_armdone'}\n")
    out = os.path.join(t, "job.out")
    open(out, "w").write("PRED=$SCRATCH/zz_v4_long_best_livejob\n")
    for n, body in (("squeue", "echo 7" if live else "exit 1"), ("scontrol", "echo StdOut=%s" % out)):
        open(os.path.join(b, n), "w").write("#!/bin/sh\n%s\n" % body)
    return plan


def test_preds_old_unnamed_only():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        out = _run(s, p, b, "--classes", "preds", "--plan", _preds(t, s, b))
        left = set(os.listdir(s))
        for gone in ("zz_v4_short_armold", "zz_v4_short_armdone", "zz_v4_short_armhist"):   # armhist: named only in history
            assert gone not in left, (gone, out)
        for kept in ("zz_v4_short_armnamed", "zz_v4_short_armnamed_seed2", "zz_v4_short_armhandoff", "zz_v4_long_best_livejob", "zz_v4_short_armnew", "zz_v4_signext",
                     "zz_catft", "zeroshot_old1"):
            assert kept in left, (kept, out)
        assert "KEPT preds zz_v4_short_armnamed: named by an open study's open work" in out
        assert "KEPT preds zz_v4_long_best_livejob: named by a live job" in out
        assert "deleted preds: 3 entries" in out
        assert len(open(os.path.join(s, "..", "m.tsv")).read().splitlines()) == 3


def test_preds_kept_when_squeue_unreadable():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        out = _run(s, p, b, "--classes", "preds", "--plan", _preds(t, s, b, live=False))
        assert "zz_v4_short_armold" in os.listdir(s) and "squeue unreadable" in out
        assert not os.path.exists(os.path.join(s, "..", "m.tsv"))


def test_listed_runs_and_preds_only():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        kit = os.path.join(p, "runs", "kit")
        for d in ("old_run/models", "keep_run", "zng_joint_x/preds", "live_run"):
            os.makedirs(os.path.join(kit, d))
        open(os.path.join(kit, "zng_joint_x", "result.json"), "w").write("{}")
        open(os.path.join(b, "scontrol"), "w").write("#!/bin/sh\necho StdOut=/nonexistent live_run\n")
        open(os.path.join(b, "squeue"), "w").write("#!/bin/sh\necho 1\n")
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("# superseded\nruns/kit/old_run\nruns/kit/zng_joint_x/preds\nruns/kit/live_run\nruns/kit/gone\n")
        out = _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        assert not os.path.exists(os.path.join(kit, "old_run")) and not os.path.exists(os.path.join(kit, "zng_joint_x", "preds"))
        assert os.path.exists(os.path.join(kit, "zng_joint_x", "result.json")) and os.path.exists(os.path.join(kit, "keep_run"))
        assert os.path.exists(os.path.join(kit, "live_run")) and "KEPT listed runs/kit/live_run" in out
        assert "ABSENT listed runs/kit/gone" in out and "deleted listed: 2 entries" in out
        assert os.path.exists(os.path.join(s, "zeroshot_old1"))      # no other class runs with --classes listed


def test_listed_scratch_preds_need_a_kept_model():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        for n in ("zz_v4_short_armm/H2", "zz_v4_short_armnom/H2", "zz_v4_long_armlong_w8_x1/H2"):
            os.makedirs(os.path.join(s, n))
        for r in ("catalog_v4_short/armm/models", "catalog_v4_short/armnom", "catalog_v4_long/armlong_w8_x1"):
            os.makedirs(os.path.join(p, "runs", r))
        open(os.path.join(p, "runs", "catalog_v4_short", "armm", "models", "m.pt"), "w").write("x")
        open(os.path.join(p, "runs", "catalog_v4_long", "armlong_w8_x1", "best.ckpt"), "w").write("x")
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("zz_v4_short_armm\nzz_v4_short_armnom\nzz_v4_long_armlong_w8_x1\n")
        out = _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        left = set(os.listdir(s))
        assert "zz_v4_short_armm" not in left and "zz_v4_long_armlong_w8_x1" not in left, out
        assert "zz_v4_short_armnom" in left and "KEPT listed zz_v4_short_armnom: no kept model" in out
        assert "deleted listed: 2 entries" in out


def test_catft_lxplus_copy_and_listed_mmap_keys():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        for d in ("zz_catft_sep", "zz_catft_emafix", "zz_catft_other", "amp_mmap_cache/k1", "amp_mmap_cache/k2",
                  "zz_cc_disk"):
            os.makedirs(os.path.join(s, d), exist_ok=True)
        os.makedirs(os.path.join(p, "runs_from_lxplus", "r"))
        open(os.path.join(p, "runs_from_lxplus", "r", "f"), "wb").write(b"\0" * 100)
        lst = os.path.join(t, "keys.txt")
        open(lst, "w").write("k1\n../zz_catft_other\nabsent\n")
        cls = ("--classes", "catft,lxplus_copy,mmap_listed", "--list", lst,
               "--expect-gib", "catft=1,lxplus_copy=1,mmap_listed=1")
        out = _run(s, p, b, *cls)       # no marker: the copy stays
        assert "no verification marker" in out and os.path.exists(os.path.join(p, "runs_from_lxplus"))
        assert not os.path.exists(os.path.join(s, "zz_catft_sep")) and os.path.exists(os.path.join(s, "zz_catft_other"))
        assert not os.path.exists(os.path.join(s, "amp_mmap_cache/k1")) and os.path.exists(os.path.join(s, "amp_mmap_cache/k2"))
        open(os.path.join(s, "zz_cc_disk", "runs_from_lxplus.verified"), "w").write("1 99")   # bytes differ
        assert "differ" in _run(s, p, b, *cls) and os.path.exists(os.path.join(p, "runs_from_lxplus"))
        open(os.path.join(s, "zz_cc_disk", "runs_from_lxplus.verified"), "w").write("1 100")
        _run(s, p, b, *cls)
        assert not os.path.exists(os.path.join(p, "runs_from_lxplus"))


def test_run_preds_only_prediction_files():
    """D678: per-event predictions in run dirs go; models, configs, metrics, logs, pools, new files and runs a live job
    names stay; an unreadable queue keeps all"""
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        old = time.time() - 3 * 86400
        files = {"runs/a/preds_val.npz": 1, "runs/a/sigma_test.npz": 1, "runs/a/preds/10_ee_uu_val_raw_pred.npy": 1,
                 "runs/kit/k1/kit_benchmark/predictions.h5": 1, "runs/kit/k1/kit_benchmark/sigma_ln.npy": 1,
                 "runs/kit/k1/kit_benchmark/kit_result.json": 0, "runs/kit/k1/kit_benchmark/kit_strata_pool.npy": 0,
                 "runs/a/preds/pool_rows.npy": 0, "runs/a/models/model_run0.pt": 0, "runs/a/config.yaml": 0,
                 "runs/a/out_0.log": 0, "runs/a/per_process_metrics.json": 0, "runs/live_run/preds_test.npz": 0,
                 "runs/new/preds_test.npz": 0, "runs_from_lxplus/c/preds_train.npz": 1, "elsewhere/preds_val.npz": 0}
        for f in files:
            q = os.path.join(p, f)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            open(q, "wb").write(b"\0" * 100)
            if not f.startswith("runs/new/"):
                os.utime(q, (old, old))
        out = os.path.join(t, "job.out")
        open(out, "w").write("run_dir=runs/live_run\n")
        for n, body in (("squeue", "exit 1"), ("scontrol", "echo StdOut=%s" % out)):
            open(os.path.join(b, n), "w").write("#!/bin/sh\n%s\n" % body)
        plan = os.path.join(t, "plan.yaml")
        open(plan, "w").write("entries:\n- id: held_one\n  status: held\n  next: {1: 'read runs/held_fam preds, sigma_stage of kit/named_kit; zng_uq/benchmark.py'}\n"
                              "  findings: ['a done read of runs/past_fam']\n- id: cc_disk\n  next: {1: 'a'}\n")
        for f in ("runs/held_fam/r/preds_val.npz", "runs/past_fam/r/preds_val.npz",
                  "runs/kit/named_kit/sigma_stage/preds_val.npz", "runs/kit/other_kit/sigma_stage/preds_val.npz",
                  "runs/kit/kit_A_uq_zgg_me2_n5_t1_pre_x_seed1/kit_benchmark/predictions.h5"):
            q = os.path.join(p, f)
            os.makedirs(os.path.dirname(q))
            open(q, "wb").write(b"\0" * 100)
            os.utime(q, (old, old))
        # a run only named by open work, no committed reader matching it, is deleted (D712)
        files.update({"runs/held_fam/r/preds_val.npz": 1, "runs/past_fam/r/preds_val.npz": 1,
                      "runs/kit/named_kit/sigma_stage/preds_val.npz": 1, "runs/kit/other_kit/sigma_stage/preds_val.npz": 1,
                      # a glob reader (analysis/zng_uq/benchmark.py: kit_A*_uq_{p}_me2_n*_t*_pre_*_seed*) an open step names
                      "runs/kit/kit_A_uq_zgg_me2_n5_t1_pre_x_seed1/kit_benchmark/predictions.h5": 0})
        txt = _run(s, p, b, "--classes", "run_preds", "--plan", plan)
        assert "queue unreadable" in txt and all(os.path.exists(os.path.join(p, f)) for f in files), txt
        open(os.path.join(b, "squeue"), "w").write("#!/bin/sh\necho 7\n")
        txt = _run(s, p, b, "--classes", "run_preds", "--plan", plan, "--dry-run")
        assert all(os.path.exists(os.path.join(p, f)) for f in files), txt
        txt = _run(s, p, b, "--classes", "run_preds", "--plan", plan)
        for f, gone in files.items():
            assert os.path.exists(os.path.join(p, f)) != bool(gone), (f, txt)
        assert "INPUT run_preds" in txt and "pool_rows.npy" in txt and "run named by a live job" in txt, txt
        assert "named by open work" not in txt and "read by analysis/zng_uq/benchmark.py of open work" in txt, txt
        assert "kit_A_uq_zgg" in open(os.path.join(s, "..", "m.tsv.kept.tsv")).read()    # cc_disk's own record ('a') keeps nothing
        assert "deleted run_preds: 10 entries" in txt, txt
        assert len(open(os.path.join(s, "..", "m.tsv")).read().splitlines()) == 10


def test_condor_q_in_worker_asks_job_schedd(monkeypatch, tmp_path):
    """inside a condor worker the bare condor_q fails; the job ad's schedd (GlobalJobId) is asked and answers, and a
    worker whose schedd and -global both fail gives None (queue unreadable, keep all)"""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import delete_debris
    b = tmp_path / "bin"; b.mkdir()
    f = b / "condor_q"
    f.write_text('#!/bin/sh\ncase "$1" in -name) [ "$2" = bigbird10.cern.ch ] && echo "7 /iwd out.txt cmd" && exit 0;; esac\n'
                 'echo "Failed to fetch ads" >&2; exit 1\n')
    f.chmod(0o755)
    ad = tmp_path / "ad"
    ad.write_text('ClusterId = 7\nGlobalJobId = "bigbird10.cern.ch#13264430.0#1796098499"\n')
    monkeypatch.setenv("PATH", f"{b}:{os.environ['PATH']}")
    monkeypatch.setenv("_CONDOR_JOB_AD", str(ad))
    assert delete_debris.condor_q().stdout.startswith("7 /iwd out.txt")
    ad.write_text('GlobalJobId = "other.cern.ch#1.0#1"\n')
    assert delete_debris.condor_q() is None


def test_listed_failed_rerun_dir_without_model_only():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        for d in ("bad/trial_1_reruns43/models", "good/trial_1_reruns43/models"):
            os.makedirs(os.path.join(p, "runs", d))
        open(os.path.join(p, "runs/good/trial_1_reruns43/models/model_run0_best.pt"), "w").write("w")
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("runs/bad/trial_1_reruns43\nruns/good/trial_1_reruns43\n")
        out = _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        assert not os.path.exists(os.path.join(p, "runs/bad/trial_1_reruns43"))
        assert os.path.exists(os.path.join(p, "runs/good/trial_1_reruns43")) and "holds a model" in out


def test_listed_failed_scratch_rerun_link_and_target():
    """a FA_RUNS_ON_SCRATCH rerun (runs/<sweep>/<trial>_rerun* -> $SCRATCH/runs/...) that failed before a model: both
    the link and its SCRATCH dir go, so job_rerun_trial.sh's exists-check lets the resubmission run (2026-12-09)"""
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        tgt = os.path.join(s, "runs/sw/trial_1_rerunfbs42")
        os.makedirs(os.path.join(tgt, "models")); os.makedirs(os.path.join(p, "runs/sw"))
        open(os.path.join(tgt, "out_0.log"), "w").write("FileNotFoundError")
        os.symlink(tgt, os.path.join(p, "runs/sw/trial_1_rerunfbs42"))
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("runs/sw/trial_1_rerunfbs42\n")
        _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        assert not os.path.lexists(os.path.join(p, "runs/sw/trial_1_rerunfbs42")) and not os.path.exists(tgt)


def test_listed_bang_rerun_dir_with_partial_model():
    """'!runs/<sweep>/<trial>_rerun*': a rerun the WORK quota cut mid-training (its best.pt partial, its eval read the
    partial model; FA-jeanzay-133ee7d0, 2026-12-09) goes with its model so the redo can run; without '!' it stays"""
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        for d in ("cut/trial_1_rerunkbs43/models", "keep/trial_1_rerunkbs43/models"):
            os.makedirs(os.path.join(p, "runs", d))
            open(os.path.join(p, "runs", d, "model_run0_best.pt"), "w").write("w")
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("!runs/cut/trial_1_rerunkbs43\nruns/keep/trial_1_rerunkbs43\n")
        out = _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        assert not os.path.exists(os.path.join(p, "runs/cut/trial_1_rerunkbs43"))
        assert os.path.exists(os.path.join(p, "runs/keep/trial_1_rerunkbs43")) and "holds a model" in out


def test_stale_alphas_only_wrong_length():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        d = os.path.join(s, "amp_data_cache"); os.makedirs(d)
        for n, rows in (("a", 5), ("b", 5)):
            np.save(os.path.join(d, n + ".npy"), np.zeros((5, 2)))
            np.save(os.path.join(d, n + ".alphas.npy"), np.zeros(rows if n == "b" else 3))
        os.environ["DATA_DIR"] = os.path.join(t, "data"); os.makedirs(os.environ["DATA_DIR"])
        out = _run(s, p, b, "--classes", "stale_alphas")
        assert "deleted stale_alphas: 1 entries" in out
        assert not os.path.exists(os.path.join(d, "a.alphas.npy")) and os.path.exists(os.path.join(d, "b.alphas.npy"))
        assert os.path.exists(os.path.join(d, "a.npy"))


def test_listed_partial_run_dir_with_bang():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        runs = os.path.join(p, "runs")
        for d in ("part/models", "other/models"):
            os.makedirs(os.path.join(runs, d))
            open(os.path.join(runs, d, "m.pt"), "w").write("x")
        open(os.path.join(b, "scontrol"), "w").write("#!/bin/sh\necho StdOut=/nonexistent\n")
        open(os.path.join(b, "squeue"), "w").write("#!/bin/sh\necho 1\n")
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("!runs/part\n")
        _run(s, p, b, "--classes", "listed", "--list", lst, "--expect-gib", "listed=1")
        assert not os.path.exists(os.path.join(runs, "part")) and os.path.exists(os.path.join(runs, "other"))


def test_listed_mmap_feature_set_only():
    """one derived-feature set inside a key (fg_preproc's pre-fix F_g features): that set goes, its key's base and
    sibling sets stay; any other nested path is ignored"""
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        c = os.path.join(s, "amp_mmap_cache", "k3", "caps")
        for d in ("feat_old", "feat_new", "base"):
            os.makedirs(os.path.join(c, d))
        lst = os.path.join(t, "keys.txt")
        open(lst, "w").write("k3/caps/feat_old\nk3/caps/base\nk3/../k2/caps/feat_x\n")
        _run(s, p, b, "--classes", "mmap_listed", "--list", lst, "--expect-gib", "mmap_listed=1")
        assert not os.path.exists(os.path.join(c, "feat_old"))
        assert os.path.exists(os.path.join(c, "feat_new")) and os.path.exists(os.path.join(c, "base"))


def test_live_text_long_queue_one_scontrol_call(tmp_path, monkeypatch):
    """over 50 queued jobs: one 'scontrol show job -o' read for all, each job's record kept by its JobId"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("dd", TOOL); dd = importlib.util.module_from_spec(spec); spec.loader.exec_module(dd)
    b = tmp_path / "bin"; b.mkdir()
    (b / "squeue").write_text("#!/bin/sh\nseq 1 60\n")
    (b / "scontrol").write_text("#!/bin/sh\n[ -n \"$4\" ] && exit 9\necho 'JobId=7 Command=run_trial_7_named StdOut=/nonexistent'\necho 'JobId=999 Command=other StdOut=/nonexistent'\n")
    for f in b.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", str(b) + os.pathsep + os.environ["PATH"])
    txt = dd.live_text()
    assert "run_trial_7_named" in txt and "other" not in txt


def test_link_listed_removes_only_the_stage_link():
    with tempfile.TemporaryDirectory() as t:
        s, p, b = _tree(t)
        run = os.path.join(p, "runs", "cc_copy")
        os.makedirs(os.path.join(run, "models")); os.makedirs(os.path.join(run, "sigma_stage"))
        open(os.path.join(run, "models", "model_run0_best.pt.gz"), "wb").write(b"\0" * 10)
        os.symlink("../models", os.path.join(run, "sigma_stage", "models"))
        lst = os.path.join(t, "list.txt")
        open(lst, "w").write("runs/cc_copy/sigma_stage/models\nruns/gone/sigma_stage/models\n")
        out = _run(s, p, b, "--classes", "link_listed", "--list", lst)
        assert not os.path.lexists(os.path.join(run, "sigma_stage", "models"))
        assert os.path.exists(os.path.join(run, "models", "model_run0_best.pt.gz"))
        assert "ABSENT link runs/gone/sigma_stage/models" in out and "deleted link_listed: 1 entries" in out
