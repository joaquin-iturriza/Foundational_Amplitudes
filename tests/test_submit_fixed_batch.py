"""sweep/submit_fixed_batch.py --skip: an earlier output's three-token lines and the first version's two-token
(arm F) lines both name the runs already submitted (repo-reviewer 2026-12-09: the old two-token parse matched none)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sweep"))
import submit_fixed_batch as sfb  # noqa: E402


def test_skip_parses_both_formats():
    text = ("ho2_scr_ggtt_n316 K s43: FA-ccin2p3-0a1b2c3d\n"
            "ho2_ftT_ggtt_n100 p43s44: FA-jeanzay-1234abcd\n"
            "ho2_scr_qqtt_n100 M s42: NO RUN ID: refused\n")
    assert sfb.skipped(text) == {"ho2_scr_ggtt_n316 K s43", "ho2_ftT_ggtt_n100 F p43s44"}


def test_partial_allotment(capsys=None):
    """site:N below the site's runs submits N of them (a capped queue); above them is refused."""
    import io, contextlib, pytest
    C = [{"study": "two-loop", "rerun": True, "seeds": [("", 42), ("", 43)], "site": "ccin2p3", "sweep": f"sw{i}",
          "trial": f"runs/sw{i}/trial_0000", "B2": 8, "h_kept": 0.1, "h_B2": 0.1, "w_kept": 0.1, "w_B2": 0.1}
         for i in range(2)]
    old = sfb.cells, sys.argv
    sfb.cells = lambda: C
    try:
        for n, want in ((3, 3), (4, 4)):
            sys.argv = ["x", "--arm", "K", "--study", "two-loop", "--work", "w", "--dry-run", f"ccin2p3:{n}"]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sfb.main()
            assert out.getvalue().count("site submit ccin2p3") == want
        sys.argv = ["x", "--arm", "K", "--study", "two-loop", "--work", "w", "--dry-run", "ccin2p3:5"]
        with pytest.raises(AssertionError):
            sfb.main()
        # moved runs spread over several sites by their allotment
        sys.argv = ["x", "--arm", "K", "--study", "two-loop", "--work", "w", "--dry-run", "--move",
                    "ccin2p3:lxplus,jeanzay", "lxplus:1", "jeanzay:3"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sfb.main()
        o = out.getvalue()
        assert o.count("site submit lxplus") == 1 and o.count("site submit jeanzay") == 3 and "ccin2p3" not in o
        assert o.count("--allow-jeanzay") == 3
        sys.argv += ["--scratch-runs", "jeanzay"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sfb.main()
        assert out.getvalue().count("FA_RUNS_ON_SCRATCH=1") == 3
    finally:
        sfb.cells, sys.argv = old
        sfb.WORK_FILES.clear()


def test_sched_hours_falls_back_to_registry(tmp_path, monkeypatch):
    """2026-12-17: Jean Zay unreachable, sacct gave nothing and every cell asserted 'no hours'; the registry's times fill
    in only for a silent site, only V100/A100 runs, never lxplus nor a site whose sacct answered (repo review)."""
    import sqlite3, subprocess, json as js
    db = tmp_path / "runs.db"
    c = sqlite3.connect(db)
    c.execute("create table runs (id, project, site, sched_id, state, running_seen, finished, summary)")
    rows = [("R1", "jeanzay", "1", "V100"), ("R2", "jeanzay", "2", ""), ("R3", "jeanzay", "3", "H100 NVL"),
            ("R4", "lxplus", "4", "V100"), ("R5", "ccin2p3", "5", "V100"), ("R6", "ccin2p3", "6", "A100")]
    for i, site, sid, g in rows:
        c.execute("insert into runs values (?,'FA',?,?,'COMPLETED',1000,4600,?)", (i, site, sid, js.dumps({"gpu": g})))
    c.commit()
    monkeypatch.setattr(sfb.os.path, "expanduser", lambda p: str(db))
    def fake(cmd, **k):   # CC answers for job 5 only; Jean Zay is silent
        return type("P", (), {"stdout": "5|00:30:00|gpu_v100|COMPLETED" if cmd[2] == "ccin2p3" else ""})()
    monkeypatch.setattr(subprocess, "run", fake)
    sfb.REGISTRY_TIMED.clear()
    assert sfb.sched_hours({r[0] for r in rows}) == {"R1": (1.0, "gpu_v100"), "R5": (0.5, "gpu_v100")}
    assert sfb.REGISTRY_TIMED == {"R1"}



if __name__ == "__main__":
    test_skip_parses_both_formats()
    test_partial_allotment()
    print("OK")


def test_part_splits_disjoint():
    """--part I/N: N calls submit disjoint runs that together are the whole arm."""
    import io, contextlib
    C = [{"study": "two-loop", "rerun": True, "seeds": [("", 42), ("", 43), ("", 44)], "site": "jeanzay", "sweep": f"sw{i}",
          "trial": f"runs/sw{i}/trial_0000", "B2": 8, "h_kept": 0.1, "h_B2": 0.1, "w_kept": 0.1, "w_B2": 0.1}
         for i in range(3)]
    old = sfb.cells, sys.argv
    sfb.cells = lambda: C
    try:
        got = []
        for i in range(2):
            sys.argv = ["x", "--arm", "K", "--study", "two-loop", "--work", "w", "--dry-run", "--part", f"{i}/2",
                        "jeanzay:%d" % (5 - i)]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                sfb.main()
            got.append([l for l in out.getvalue().splitlines() if "site submit" in l])
        assert len(got[0]) == 5 and len(got[1]) == 4
        assert not set(got[0]) & set(got[1])
    finally:
        sfb.cells, sys.argv = old


def test_missing_reads_ls_errors():
    """missing(): the globs ls cannot access are the absent inputs (the 2026-12-09 Jean Zay parent gap)"""
    import types
    c = {"trial": "runs/sw/trial_0001", "sweep": "x"}
    old = sfb.subprocess.run, sfb.parent
    sfb.parent = lambda c: "runs/ltu_pre_maitre_TL3/trial_0000"
    sfb.subprocess.run = lambda *a, **k: types.SimpleNamespace(stdout=(
        "ls: cannot access 'runs/ltu_pre_maitre_TL3/trial_0000/models/model_run0_best.pt*': No such file or directory\n"))
    try:
        paths = sfb.inputs(c, "")
        assert paths == ["runs/sw/trial_0001/config.yaml", "runs/ltu_pre_maitre_TL3/trial_0000/models/model_run0_best.pt*"]
        assert sfb.missing("jeanzay", paths) == [paths[1]]
        assert sfb.inputs(c, "p43")[1].startswith("runs/ho2_pre_T_s43/")
    finally:
        sfb.subprocess.run, sfb.parent = old


def test_only_filters_searches():
    """--only REGEX: only the matching searches' runs (2026-12-15: the 10 searches added to the figure after step 29)."""
    import io, contextlib
    C = [{"study": "two-loop", "rerun": True, "seeds": [("", 42), ("", 43), ("", 44)], "site": "jeanzay", "sweep": n,
          "trial": f"runs/{n}/trial_0000", "B2": 8, "h_kept": 0.1, "h_B2": 0.1, "w_kept": 0.1, "w_B2": 0.1}
         for n in ("ho2_ftT_uugg_n3162", "ho2_ftTb_uugg_n3162", "ho2_ftTU2srch_ggtt_n100")]
    old = sfb.cells, sys.argv
    sfb.cells = lambda: C
    try:
        sys.argv = ["x", "--arm", "K", "--study", "two-loop", "--work", "w", "--dry-run", "--only",
                    r"_ft(Tb|TU2srch|TLLU2srch)_", "jeanzay:6"]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sfb.main()
        o = out.getvalue()
        assert o.count("site submit jeanzay") == 6 and "ho2_ftT_uugg_n3162 " not in o
    finally:
        sfb.cells, sys.argv = old
        sfb.WORK_FILES.clear()
