import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sweep"))
import prune


def test_caches_keeps_pools(tmp_path, monkeypatch):
    monkeypatch.setattr(prune.siteconf, "SCRATCH", str(tmp_path))
    d = tmp_path / "amp_data_cache"
    d.mkdir()
    old = time.time() - 86400 * 365
    names = [p + s for p in ("v4_", "pp13v4_", "pp13_", "dsh_", "ee4_") for s in ("a.npy", "a.recipe.json")]
    kept = ["dc_bb_bb_13000-13000GeV_train_lhe_amplitudes.npy", "dc_bb_bb_13000-13000GeV_train_lhe_amplitudes.alphas.npy"]
    for n in names + kept + ["other.npy", "dc_notaprocess_x.npy"]:
        (d / n).write_text("x")
        os.utime(d / n, (old, old))
    prune.caches(30, True)
    assert all((d / n).exists() for n in names + kept)   # a recipe (catalog_daniel_all) names dc_bb_bb
    assert not (d / "other.npy").exists() and not (d / "dc_notaprocess_x.npy").exists()


def _holds_repo(tmp_path, monkeypatch, plan="entries: []\n", studies="# Studies\n", holds=()):
    """a checkout with its STUDIES.md and frozen plan, and the CCORCH_HOLDS `site` passes (design H11)"""
    import json
    (tmp_path / "plan").mkdir(exist_ok=True)
    (tmp_path / "plan" / "plan.yaml").write_text(plan)
    (tmp_path / "STUDIES.md").write_text(studies)
    monkeypatch.setattr(prune, "REPO", str(tmp_path))
    monkeypatch.setenv("CCORCH_HOLDS", json.dumps({"ts": time.time(), "holds": [list(h) for h in holds],
                                                   "studies_blob": prune.git_blob(str(tmp_path / "STUDIES.md"))}))


def test_open_entry_sweeps_protected(tmp_path, monkeypatch, capsys):
    _holds_repo(tmp_path, monkeypatch, "entries:\n- {id: a, status: running, match: 'llmcmp_*,x_*'}\n"
                "- {id: b, status: done, match: 'old_*'}\n")
    holds = prune.open_holds()
    assert holds == [("a", "llmcmp_*"), ("a", "x_*")]
    monkeypatch.setattr(prune.siteconf, "PROJECT_DIR", str(tmp_path))
    for sw in ("llmcmp_a", "old_a"):
        (tmp_path / "runs" / sw / "trial_0001").mkdir(parents=True)
    assert prune.plan_sweep("llmcmp_a", {}, set(), False, holds=holds) is None
    assert "PROTECTED runs/llmcmp_a/trial_0001 (open study a)" in capsys.readouterr().out
    assert prune.plan_sweep("old_a", {}, set(), False, holds=holds) is not None


def test_newest_mtime_skips_vanished_file(tmp_path, monkeypatch):
    (tmp_path / "a").write_text("x"); (tmp_path / "b").write_text("y")
    real = os.path.getmtime
    def flaky(p):
        if p.endswith("b"):
            raise FileNotFoundError(p)
        return real(p)
    monkeypatch.setattr(os.path, "getmtime", flaky)
    assert prune.newest_mtime(str(tmp_path)) == real(str(tmp_path / "a"))


def test_prune_copies_survives_vanished_file(tmp_path, monkeypatch, capsys):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import prune_copies
    for n, v in ((1, 1.0), (2, 2.0)):
        td = tmp_path / "runs" / "sw" / ("trial_%d" % n)
        (td / "models").mkdir(parents=True)
        (td / "models" / "model_run1.pt").write_text("x")
        (td / "config.yaml").write_text("training: {iterations: 5}\n")
        (td / "out_1.log").write_text("val_loss_no_reg: %s\n" % v)
        (td / "gone.txt").write_text("x")
    real = os.path.getmtime
    def flaky(p):
        if p.endswith("gone.txt"):
            raise FileNotFoundError(p)
        return real(p)
    monkeypatch.setattr(os.path, "getmtime", flaky)
    monkeypatch.setattr(prune_copies, "referenced", lambda: set())
    _holds_repo(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["prune_copies", str(tmp_path / "runs")])
    prune_copies.main()
    assert "2 trials with models" in capsys.readouterr().out
