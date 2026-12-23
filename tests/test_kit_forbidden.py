#!/usr/bin/env python3
"""tools/kit_forbidden.py and .claude/hooks/kit_value_guard.py (D808): a diff or plan write adding a listed value is
refused without printing it, ordinary text passes, an absent list passes with a warning.
Run: python3 tests/test_kit_forbidden.py"""
import _tmpdir  # noqa: F401
import json, os, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import kit_forbidden as kf  # noqa: E402

SECRET = "3.14159265"
D = tempfile.mkdtemp()
kf.LIST = os.path.join(D, "forbidden_values.txt")
open(kf.LIST, "w").write(SECRET + "\tderived/x.json\n")
DIFF = "+++ b/plan/x.yaml\n@@ -1,0 +1,2 @@\n+ordinary 12.5 and 7\n+slope = -%s here\n" % SECRET


def test_diff_refused_without_value():
    assert kf.hits_in_diff(DIFF) == ["plan/x.yaml:2 (listed from derived/x.json)"]
    assert SECRET not in "".join(kf.hits_in_diff(DIFF))


def test_ordinary_passes():
    assert kf.hits_in_diff("+++ b/a\n@@ -0,0 +1 @@\n+loss 0.123 at step 4000, 3.1415926 and 13.14159265\n") == []


def test_step_rate_formula_passes():
    f = "wall = 3.4567891 * steps / 12.345678 + 0.00123456789 s; rate 1234.5678901 it/s"
    assert kf.hits_in_diff("+++ b/plan.yaml\n@@ -0,0 +1 @@\n+" + f + "\n") == []
    assert kf.hits_in_lines([f]) == []


def test_build_skips_one_loop_benchmark():
    import inspect
    src = inspect.getsource(kf._cand)
    assert "ours_site.json" in src and "data/foundational/2-loop" in src and '"data/**/*.json"' not in src
    assert kf.hits_in_diff("+++ b/a\n@@ -0,0 +1 @@\n+x = 1.2345678901\n") == []   # a one-loop value, unlisted: passes


def test_absent_list_passes_with_warning():
    old, kf.LIST = kf.LIST, os.path.join(D, "none.txt")
    try:
        assert kf.hits_in_diff(DIFF) == []
    finally:
        kf.LIST = old


def test_hook_refuses_commit():
    r = subprocess.run(["git", "-C", D, "init", "-q"], capture_output=True)
    open(os.path.join(D, "f"), "w").write("x = %s\n" % SECRET)
    subprocess.run(["git", "-C", D, "add", "f"], check=True)
    kf.ROOT = D
    assert kf.check_staged() == ["f:1 (listed from derived/x.json)"]
    open(os.path.join(D, "f"), "w").write("x = 2\n")
    subprocess.run(["git", "-C", D, "add", "f"], check=True)
    assert kf.check_staged() == []


def test_small_rational_ratio_passes_real_value_refused():
    """Misfire 2026-12-18: 9/7 (a histogram count ratio in a curve spec) matched a listed string by coincidence."""
    ratio = repr(9 / 7)      # 1.2857142857142858
    rx = {ratio: "derived/checks.json", SECRET: "derived/x.json"}
    d = "+++ b/analysis/loop_r/data/curve_specs/a.json\n@@ -0,0 +1 @@\n+   %s,\n"
    assert kf.hits_in_diff(d % ratio, rx=rx) == []
    assert kf.hits_in_diff(d % SECRET, rx=rx) == ["analysis/loop_r/data/curve_specs/a.json:1 (listed from derived/x.json)"]
    assert kf.small_rational(ratio) and not kf.small_rational(SECRET) and not kf.small_rational(repr(0.1234567891234))


def test_log_grid_bin_edge_passes_real_value_refused():
    """Misfire 2026-12-21: log-spaced bin edges of two fg_preproc delta specs matched listed strings by coincidence."""
    edge = "6.8129206905796085e-06"      # 10**(-31/6)
    rx = {edge: "figs/uugg_H2_over_H1sq.data.json", SECRET: "derived/x.json"}
    d = "+++ b/analysis/fg_preproc/figs/a.spec.json\n@@ -0,0 +1 @@\n+    %s,\n"
    assert kf.hits_in_diff(d % edge, rx=rx) == []
    assert kf.hits_in_diff(d % SECRET, rx=rx) == ["analysis/fg_preproc/figs/a.spec.json:1 (listed from derived/x.json)"]
    assert kf.log_grid(edge) and not kf.log_grid(SECRET) and not kf.log_grid("0.1234567891234")


def test_own_benchmark_value_in_kit_figure_not_listed():
    """Misfire 2026-12-21: sqrt_s of our own one-loop benchmark points (ours_site.json) are the x axis of a KIT
    figure's data, so 676 values of interf_read_v4_uux_hhvevex.json matched listed strings."""
    d = tempfile.mkdtemp()
    for sub in ("derived", "figs", "data/foundational/2-loop"):
        os.makedirs(os.path.join(d, sub))
    own, kit = 652.1263843363944, 0.123456789012345
    json.dump({"p": {"sqrt_s": [own]}}, open(os.path.join(d, "derived", "ours_site.json"), "w"))
    json.dump([{"xy": [[own, kit]]}], open(os.path.join(d, "figs", "f.data.json"), "w"))
    open(os.path.join(d, "notes_kit_twoloop.txt"), "w").write("")
    old = kf.DIR
    kf.DIR = d
    try:
        vals = kf._strings(kf._cand())
    finally:
        kf.DIR = old
    assert repr(own) not in vals and repr(kit) in vals


def _hook(cmd, cwd):
    env = dict(os.environ, KIT_FORBIDDEN_LIST=kf.LIST)
    r = subprocess.run([sys.executable, os.path.join(ROOT, ".claude", "hooks", "kit_value_guard.py")], env=env,
                       input=json.dumps({"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": cwd}),
                       capture_output=True, text=True)
    assert SECRET not in r.stderr
    return r.returncode


def test_worktree_and_main_isolation():
    g = lambda *a, cwd: subprocess.run(["git", "-C", cwd] + list(a), check=True, capture_output=True)
    main, wt = os.path.join(D, "main"), os.path.join(D, "wt")
    os.makedirs(main)
    g("init", "-q", cwd=main)
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "i", cwd=main)
    g("worktree", "add", "-q", wt, "-b", "wtb", cwd=main)
    open(os.path.join(main, "dirty"), "w").write("x = %s\n" % SECRET)       # another agent's untracked/dirty work
    g("add", "dirty", cwd=main)
    open(os.path.join(wt, "ok"), "w").write("fine 1\n")
    g("add", "ok", cwd=wt)
    # (b) a clean worktree commit is not refused for the main checkout's staged file, from either cwd
    assert _hook("git -C %s commit -m x" % wt, main) == 0
    assert _hook("git commit -m x", wt) == 0
    # (a) a worktree commit that adds a listed value is refused, by -C and by cwd
    open(os.path.join(wt, "bad"), "w").write("y = %s\n" % SECRET)
    g("add", "bad", cwd=wt)
    assert _hook("git -C %s commit -m x" % wt, main) == 2
    assert _hook("git commit -m x", wt) == 2
    assert _hook("cd %s && git commit -m x" % wt, main) == 2
    # and the main checkout's own staged value is refused there
    assert _hook("git commit -m x", main) == 2
    assert _hook("x=1; cd %s && git -C . commit -m x" % wt, main) == 2          # a later cd reaches the worktree's value


def test_later_cd_checks_the_worktree_not_main():
    """The misfire: `x=1; cd <worktree> && git commit` was read against the main checkout's staged file."""
    g = lambda *a, cwd: subprocess.run(["git", "-C", cwd] + list(a), check=True, capture_output=True)
    main, wt = os.path.join(D, "main2"), os.path.join(D, "wt2")
    os.makedirs(main)
    g("init", "-q", cwd=main)
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "i", cwd=main)
    g("worktree", "add", "-q", wt, "-b", "wtb2", cwd=main)
    open(os.path.join(main, "dirty"), "w").write("x = %s\n" % SECRET)
    g("add", "dirty", cwd=main)
    open(os.path.join(wt, "ok"), "w").write("fine 1\n")
    g("add", "ok", cwd=wt)
    assert _hook("x=1; cd %s && git commit -m x" % wt, main) == 0
    assert _hook("cd %s; git commit -m x" % os.path.basename(wt), os.path.dirname(wt)) == 0
    assert _hook("x=1; git -C %s commit -m x" % wt, main) == 0
    assert _hook("x=1; cd - && git commit -m x", main) == 2                 # an unresolvable cd: checked as today (main)
    open(os.path.join(wt, "bad"), "w").write("y = %s\n" % SECRET)
    g("add", "bad", cwd=wt)
    assert _hook("x=1; cd %s && git commit -m x" % wt, main) == 2
    assert _hook("x=1; git -C %s commit -m x" % wt, main) == 2


# Two-loop scope rule. Every made-up number is assembled at run time, so this file itself holds no decimal on a line
# naming the two loops (the rule would refuse it); none of them is KIT's.
DOT = "."
V = "1" + DOT + "234"          # made up
W = "0" + DOT + "987"          # made up
# 140e31a0e's line, replayed with a made-up value (the real one is KIT's): a rounded ratio the 8-digit list cannot hold
LEAK = "    alpha_s^2: U2 = BCF / (4 pi^2) (KIT / BCF = %s at beta = 1/80\n" % V


def test_twoloop_rounded_ratio_refused():
    d = "+++ b/analysis/kit_twoloop/u2.py\n@@ -16,0 +17,1 @@\n+" + LEAK
    assert kf.hits_in_diff(d, rx={}) == ["analysis/kit_twoloop/u2.py:17 (a decimal in two-loop scope)"]
    # the same words in any other file are caught by the KIT / BCF name, a two-loop test file by its path
    assert kf.hits_in_diff("+++ b/tools/kit_x.py\n@@ -0,0 +1 @@\n+" + LEAK, rx={})
    assert kf.hits_in_diff("+++ b/tests/test_kit_twoloop_u2.py\n@@ -0,0 +1 @@\n+    assert abs(r - %s) < 1\n" % W, rx={})
    assert kf.unsourced("plan/plan.yaml", "two-loop t t~ median %s at threshold" % W)
    assert kf.unsourced("", "kit_twoloop u2.py: ratio %s on q q~" % V)    # a commit message
    assert kf.unsourced("plan/plan.yaml", "ho_gg_tt pool: median %s" % W)   # a line naming a two-loop pool
    assert kf.unsourced("tools/kit_hardps.py", "    x = %s" % W)            # a two-loop tool, by its path
    assert not kf.unsourced("analysis/kit_twoloop/u2.py", "  BCF, arXiv:1312.6279, Z factor arXiv:0908.3676")


def test_tagged_kit_like_number_refused():
    """Joaquin 2026-12-08: no tag lets a KIT-derived number through (the old src: exemption is gone)."""
    tagged = ["    r = %s   # src: arXiv:1312.6279 eq. (12)" % W, "    r = %s   # src: BCF" % V,
              "KIT / BCF = %s (src: KIT email 2026-12-04)" % V]
    d = "+++ b/analysis/kit_twoloop/u2.py\n@@ -0,0 +1,3 @@\n" + "".join("+%s\n" % l for l in tagged)
    assert kf.hits_in_diff(d, rx={}) == ["analysis/kit_twoloop/u2.py:%d (a decimal in two-loop scope)" % i for i in (1, 2, 3)]
    assert kf.unsourced("plan/plan.yaml", "two-loop ratio %s  # src: BCF" % V)
    assert kf.unsourced("", tagged[2])


def test_twoloop_integer_or_one_loop_passes():
    ok = ["    CF = 4 / 3   # colour factor", "    for i in range(80):", "  see arXiv:1312.6279 eqs (3)-(4)"]
    assert kf.hits_in_diff("+++ b/analysis/kit_twoloop/u2.py\n@@ -0,0 +1,3 @@\n" + "".join("+%s\n" % l for l in ok), rx={}) == []
    assert not kf.unsourced("tools/kit_zoom.py", "one-loop median %s at threshold" % W)   # one loop: not in scope (D889)


def test_constants_file_exempt_but_reviewed():
    """twoloop_constants.py may hold published decimals; a change to it is refused unless its sha256 is reviewed."""
    import hashlib
    assert not kf.unsourced(kf.CONSTANTS, "GQ = %s   # two-loop gamma'_q" % W)
    r = tempfile.mkdtemp()
    g = lambda *a: subprocess.run(["git", "-C", r, "-c", "user.name=t", "-c", "user.email=t@t"] + list(a), check=True, capture_output=True)
    g("init", "-q")
    os.makedirs(os.path.join(r, "tools"))
    open(os.path.join(r, kf.REVIEWED), "w").write("# sha256 reviewer date\n")
    open(os.path.join(r, kf.CONSTANTS), "w").write("A = 1\n")
    g("add", "-A"); g("commit", "-q", "--no-verify", "-m", "i")
    assert kf.constants_unreviewed(r) == []                       # unchanged: nothing to review
    body = ("A = %s\n" % W).encode()
    open(os.path.join(r, kf.CONSTANTS), "wb").write(body)
    g("add", kf.CONSTANTS)
    h = kf.constants_unreviewed(r)
    assert len(h) == 1 and "not in" in h[0]                       # changed, unreviewed: refused
    g("stash", "-q")
    open(os.path.join(r, kf.REVIEWED), "a").write("%s reviewer-x 2026-12-08\n" % hashlib.sha256(body).hexdigest())
    g("commit", "-q", "--no-verify", "-am", "review")
    g("stash", "pop", "-q"); g("add", kf.CONSTANTS)
    assert kf.constants_unreviewed(r) == []                       # its hash reviewed at HEAD: passes
    open(os.path.join(r, kf.CONSTANTS), "a").write("B = 2\n")
    g("add", kf.CONSTANTS)
    assert kf.constants_unreviewed(r)                             # any further edit: refused again


def test_lm2_loop_key_not_twoloop():
    # "lm2_loop" (log|M|^2, loop) in a catalog_case caption key is no "2 loop" (it flagged the caption numbers)
    assert not kf.unsourced("backups/catalog_case/caps.json", '  "catcase_lm2_loop": "bins %s and 1e4",' % W)
    assert kf.unsourced("tools/x.py", "the 2_loop value %s" % W)


def test_catalog_v4_gg_hh_loop_not_twoloop():
    """catalog_v4 v4_gg_hh_loop is a one-loop catalog process, not a two-loop pool; a real two-loop pool still is."""
    assert not kf.unsourced("analysis/extrap_explain/data/x.json", '"v4_gg_hh_loop": %s' % W)
    assert kf.unsourced("analysis/extrap_explain/data/x.json", '"gg_hh_lc": %s' % W)


def test_size_rule_replays_removed_lines():
    """D903: the removed recipe and generator lines that stated a two-loop file's sizes are refused (fake sizes here,
    never KIT's), the design's training sizes and seeds and a line outside two-loop scope pass."""
    old, kf.SIZES, kf._SZ = kf.SIZES, os.path.join(D, "forbidden_sizes.txt"), None
    open(kf.SIZES, "w").write("7357\n735\n4321\n")
    try:
        gen = '    "ggtt": ("kit_ho_gg_tt__vb2", [TT_LO, 1000], 7357, 735, 4321, [100, 316, 1000, 2000]),'
        rec = "  - {name: kit_ho_gg_tt__vb2, sqrts: [TT_LO, 1000], n_train: 2000, n_val: 735, n_test: 4321}"
        cmt = "# kit_twoloop_data: two-loop target ggtt; val its last 735, test bulk_test"
        d = ("+++ b/sweep/gen_ho2.py\n@@ -0,0 +1 @@\n+%s\n+++ b/recipes/ho2_TLL_ggtt.yaml\n@@ -0,0 +1,2 @@\n+%s\n+%s\n"
             % (gen, cmt, rec))
        assert kf.hits_in_diff(d, rx={}) == ["sweep/gen_ho2.py:1 (a two-loop file size)",
                                             "recipes/ho2_TLL_ggtt.yaml:1 (a two-loop file size)",
                                             "recipes/ho2_TLL_ggtt.yaml:2 (a two-loop file size)"]
        assert "7357" not in "".join(kf.hits_in_diff(d, rx={}))
        new = "  - {name: kit_ho_gg_tt__vb2, sqrts: [TT_LO, 1000], n_train: 2000, n_val: rest, n_test: atmost:1000}"
        assert kf.hits_in_diff("+++ b/recipes/ho2_TLL_ggtt.yaml\n@@ -0,0 +1 @@\n+%s\n" % new, rx={}) == []
        assert not kf.size_hit("sweep/gen_ho2.py", "    seeds = [42, 43, 44]")
        assert not kf.size_hit("recipes/catalog.yaml", "  - {name: ee_uug, n_train: 7357}")   # not two-loop scope
        assert kf.size_hit("", "kit_ho_gg_tt pool has 7357 points")                        # a commit message
        # 2026-12-20 misfire: a one-loop STUDIES.md section's counts next to the words "two-loop"
        assert not kf.size_hit("", "two-loop pool is not used; 735 events", True)           # a count under MIN_SIZE
        assert kf.size_hit("sweep/gen_ho2.py", "n_val: 735")                                 # a file: any size
        d = "+++ b/STUDIES.md\n@@ -0,0 +1 @@\n+two-loop is out of scope here, 7357 events\n"
        assert kf.hits_in_diff(d, rx={}, text_of=lambda fn: ["## loop_r: x", "two-loop"]) == []
        assert kf.hits_in_diff(d, rx={}, text_of=lambda fn: ["## kit_x: x"]) == ["STUDIES.md:1 (a two-loop file size)"]
    finally:
        kf.SIZES, kf._SZ = old, None


def test_generic_tolerances_need_a_reviewed_entry():
    """The seed_read.py lines rule 2 refused (rtol, log floor, plotting alpha): refused when unlisted, allowed when listed
    by a reviewer and matching no KIT value or rounding; the empty list changes nothing."""
    lines = ["    assert np.isclose(tr, R[rw], rtol=1e-5).mean() > s.ROW_MATCH, d",
             "recs += [{\"y\": float(max(y, 1e-12))}]", "arms = {\"open\": True, \"alpha\": 0.5}",
             "tol = 0.37   # also a rounding of a KIT value"]
    fn = "analysis/kit_twoloop/seed_read.py"
    old = (kf.GENERIC, kf.DIR, kf._cand)
    d = tempfile.mkdtemp()
    open(os.path.join(d, "leaked_values.txt"), "w").write("")
    kf.DIR, kf._cand = d, lambda: [(0.3712345678, "x"), (0.5123456789, "x"), (0.25123456, "x"), (1.2345e-5, "x"), (1.2345e-12, "x")]   # 1-digit roundings: 0.5, 1e-5, 1e-12
    try:
        kf.GENERIC = os.path.join(d, "none")                       # no list: all refused
        kf.generic_ok.cache_clear()
        assert all(kf.unsourced(fn, l) for l in lines)
        kf.GENERIC = os.path.join(d, "g.reviewed")
        open(kf.GENERIC, "w").write("# v\twhy\treviewer\tdate\n1e-5\trow match\trev\t2026-12-08\n1e-12\tlog floor\trev\t2026-12-08\n"
                                    "0.5\talpha\trev\t2026-12-08\n0.37\tx\trev\t2026-12-08\n0.51\tx\trev\t2026-12-08\n1e-6\tno reviewer\t\t\n")
        kf.generic_ok.cache_clear()
        assert [bool(kf.unsourced(fn, l)) for l in lines] == [False, False, False, False]   # 0.37 only rounds a KIT value: listed, so passes (D917)
        assert kf.unsourced(fn, "x = 1e-6") and kf.unsourced(fn, "x = 0.25")                # incomplete / unlisted entry
        assert not kf.unsourced(fn, "x = 0.51")                                              # listed 2-digit rounding passes
        assert kf.unsourced(fn, "x = 0.3712345678")                                          # unlisted exact KIT value
        open(kf.GENERIC, "a").write("0.3712345678\tx\trev\t2026-12-08\n0.37123\tx\trev\t2026-12-08\n")
        kf.generic_ok.cache_clear()
        assert kf.unsourced(fn, "x = 0.3712345678")                                          # listed exact KIT value: still refused
        assert not kf.unsourced(fn, "x = 0.37123")                                           # listed 5-digit rounding passes (D917)
        assert kf.unsourced(fn, "x = 0.37124")    # unlisted constant: refused
    finally:
        kf.GENERIC, kf.DIR, kf._cand = old
        kf.generic_ok.cache_clear()


def test_studies_phrase_outside_kit_section_not_scope():
    """The kit value guard refused loop_r step [28] and loop_transfer_uudd step [36] (one-loop decimals on a long line
    holding a quoted "two loop" request / "two-loop model"): outside a kit_* section the bare phrase is no scope; a
    kit_* section, a KIT / BCF name or a two-loop pool name in any section still is. Replays the current STUDIES.md diff."""
    sec = ["## loop_r: x", "  - [28] a 7%s658 coefficient; 'also try two loop too'" % DOT, "## kit_twoloop_data: y", "  - two-loop ratio %s" % V,
           "## loop_transfer_uudd: z", "  - [36] median B2/B* 1%s49, transfer_b2 is the two-loop model" % DOT, "  - ho_gg_tt pool %s" % W]
    d = "+++ b/STUDIES.md\n@@ -0,0 +1,7 @@\n" + "".join("+%s\n" % l for l in sec)
    assert kf.hits_in_diff(d, rx={}) == ["STUDIES.md:%d (a decimal in two-loop scope)" % i for i in (2, 4, 6, 7)]   # no text_of: whole scope
    assert kf.hits_in_diff(d, rx={}, text_of=lambda fn: sec) == ["STUDIES.md:%d (a decimal in two-loop scope)" % i for i in (4, 7)]
    f = os.path.join(ROOT, "STUDIES.md")
    if os.path.exists(f):   # the live file as committed work stands: lines 269 and 307 pass
        L = open(f).read().splitlines()
        assert not kf.unsourced("STUDIES.md", L[268], kit_section=kf._kit_section(L, 269))
        assert not kf.unsourced("STUDIES.md", L[306], kit_section=kf._kit_section(L, 307))


def test_push_judges_studies_line_by_its_section():
    """check_push refused one-loop STUDIES.md prose naming a quoted "two loop" request (2026-12-20): it ran the whole
    range as one diff with no file text, so the section rule never applied. Replays it in a throwaway repo."""
    with tempfile.TemporaryDirectory() as r:
        g = lambda *a: subprocess.run(["git", "-C", r, "-c", "user.name=t", "-c", "user.email=t@t"] + list(a), check=True, capture_output=True)
        g("init", "-q", "-b", "trunk")
        g("commit", "-q", "--allow-empty", "-m", "base")
        g("update-ref", "refs/remotes/origin/trunk", "HEAD")
        open(os.path.join(r, "STUDIES.md"), "w").write("## loop_r: x\n  - 'also try two loop too' 7%s658\n" % DOT)
        g("add", "STUDIES.md"); g("commit", "-q", "-m", "one-loop prose")
        assert kf.check_push(r) == []
        open(os.path.join(r, "STUDIES.md"), "a").write("## kit_twoloop_data: y\n  - two-loop ratio %s\n" % V)
        g("commit", "-q", "-am", "kit section")
        assert kf.check_push(r) == ["STUDIES.md:4 (a decimal in two-loop scope)"]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
    print("ok")


def test_arxiv_id_is_no_two_loop_value():
    """2312.12242 beside "two loops" (loop_r design_step27.txt, 2026-12-21) is an arXiv id, not a value."""
    for l in ("two-loop factorisation with massive loops, arXiv:2312.12242 (abstract only)",
              "two loops: 2312.12242 and 2312.12242v2, hep-ph/0507011",
              "two loops: 2312.12242 and hep-ph/0507011v2"):
        assert not kf.unsourced("analysis/loop_r/design_step27.txt", l), l
    assert kf.unsourced("analysis/loop_r/design_step27.txt", "two loops, arXiv:2312.12242, value %s" % W)
    assert kf.unsourced("analysis/loop_r/design_step27.txt", "two loops: 2312.12242 and %s" % W)


def test_bare_arxiv_id_only_when_valid():
    """1520.43817 (month 20) and 2312.1224 (4 decimals after 1501) are values, not ids (repo-reviewer, 2026-12-21)."""
    f = "analysis/loop_r/design_step27.txt"
    for v in ("1520.43817", "2312.1224", "152.43817"):
        assert kf.unsourced(f, "two loops: finite part " + v), v
    for ok in ("2312.12242", "1312.6279", "0907.1234v2"):
        assert not kf.unsourced(f, "two loops: " + ok), ok
