"""submit_guard's data check (E3072): the training recipe an arm picks, and the pass for a job chained on its prebuild.
The site read itself (tools/check_site_data.py over `site run`) is not run here."""
import _tmpdir  # noqa: F401  (temp files under one dir removed at exit)
import os, sqlite3, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".claude", "hooks"))
import cmdparse  # noqa: E402
import submit_guard as g  # noqa: E402

SCRIPT = open(os.path.join(ROOT, "scripts", "job_catalog_v3_short.sh")).read()


def test_arm_recipe():
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_default50") == "recipes/catalog_v4_default50_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_default25_seed2") == "recipes/catalog_v4_default25_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon_pp_seed2") == "recipes/catalog_v4_pp_mixed_train.yaml"
    assert g.arm_recipe(SCRIPT, "v4_dimensionless_muon") == "recipes/catalog_v4_base_train.yaml"
    assert g.arm_recipe(SCRIPT, "dimensionless") == "recipes/catalog_v3_train.yaml"        # the default before the case
    assert g.arm_recipe("echo no recipe\n", "x") is None


def _db(rows):
    f = tempfile.NamedTemporaryFile(suffix=".db", delete=False).name
    c = sqlite3.connect(f)
    c.execute("CREATE TABLE runs (id TEXT, project TEXT, site TEXT, job TEXT, sched_id TEXT, state TEXT, note TEXT)")
    c.executemany("INSERT INTO runs VALUES (?,?,?,?,?,?,?)", rows)
    c.commit(); c.close()
    return f


def test_chained_on_prebuild_passes_without_read():
    g.RUNS_DB = _db([("FA-ccin2p3-a", "FA", "ccin2p3", "scripts/job_catalog_v4_regen.sh", "111", "PENDING",
                      "mixture prebuild catalog_v4_default50_train.yaml shard 0 of 8"),
                     ("FA-ccin2p3-b", "FA", "ccin2p3", "scripts/job_catalog_v3_short.sh", "222", "RUNNING", "smoke")])
    calls = []
    g._site_data_ok = lambda site, r: (calls.append(r), (False, "missing"))[1]
    sub = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x --hdr=--dependency=afterok:%s -- %s"
    assert g.data(cmdparse.commands(sub % ("111", "v4_dimensionless_muon_default50"))) == [] and not calls
    # chained on a job that is not its prebuild (the smoke, as on 2026-10-30): read on the site, refused
    assert g.data(cmdparse.commands(sub % ("222", "v4_dimensionless_muon_default50"))) and calls
    # the prebuild of the other recipe does not cover default25
    assert g.data(cmdparse.commands(sub % ("111", "v4_dimensionless_muon_default25")))
    # not FA, a dry --check: never read
    calls.clear()
    assert g.data(cmdparse.commands("site submit ccin2p3 XX scripts/job_catalog_v3_short.sh -- v4_dimensionless_muon")) == []
    assert g.data(cmdparse.commands("site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --check -- "
                                    "v4_dimensionless_muon")) == [] and not calls


def test_eval_mode_skips_train_recipe_unless_sigma_stage():
    g._site_data_ok = lambda site, r: (False, "missing")
    sub = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- %s eval"
    assert g.data(cmdparse.commands(sub % "dan_c_best")) == []
    assert g.data(cmdparse.commands(sub % "v4_het_long_best"))


def test_prebuild_job_itself_not_refused():
    g._site_data_ok = lambda site, r: (False, "missing")
    cmd = ("site submit ccin2p3 FA scripts/prebuild_recipes.sh --item draft_rewrite -- "
           "recipes/catalog_v3_lowloss_probes.yaml")
    assert g.data(cmdparse.commands(cmd)) == []


def test_refused_command_keeps_its_pick_unit():
    """a submission refused by another check (here data) does not spend the unit of `site pick` it was allotted."""
    import json, time
    home = tempfile.mkdtemp()
    pl = os.path.join(home, ".local", "share", "ccorch", "placement")
    os.makedirs(pl)
    f = os.path.join(pl, "FA.json")
    json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 1}}, open(f, "w"))
    old_home, old_test = os.environ.get("HOME"), os.environ.get("SUBMIT_TEST")
    os.environ["HOME"] = home
    os.environ.pop("SUBMIT_TEST", None)
    g.RUNS_DB = _db([])
    g.design = lambda *a: []
    g.budget = lambda *a: []
    g.decided_check = lambda *a: []   # the arm departs from decided settings; these tests are about placement
    try:
        cmd = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- v4_dimensionless_muon_default50"
        g._site_data_ok = lambda site, r: (False, "missing")
        assert any(p.startswith("data:") for p in g.problems({"tool_input": {"command": cmd}}))
        assert json.load(open(f))["quota"]["ccin2p3"] == 1
        g._site_data_ok = lambda site, r: (True, "ok")
        assert g.problems({"tool_input": {"command": cmd}}) == []
        assert json.load(open(f))["quota"]["ccin2p3"] == 0
    finally:
        os.environ["HOME"] = old_home or ""
        if old_test is not None:
            os.environ["SUBMIT_TEST"] = old_test


def test_refused_submit_returns_its_pick_unit():
    """`site submit` itself refusing (dirty working copy) returns the unit the guard spent; a success keeps it spent."""
    import json, time
    home = tempfile.mkdtemp()
    pl = os.path.join(home, ".local", "share", "ccorch", "placement")
    os.makedirs(pl)
    f = os.path.join(pl, "FA.json")
    old_home, old_test = os.environ.get("HOME"), os.environ.get("SUBMIT_TEST")
    os.environ["HOME"] = home
    os.environ.pop("SUBMIT_TEST", None)
    g.RUNS_DB = _db([])
    g.design = lambda *a: []
    g.budget = lambda *a: []
    g.decided_check = lambda *a: []   # the arm departs from decided settings; these tests are about placement
    g._site_data_ok = lambda site, r: (True, "ok")
    cmd = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- v4_dimensionless_muon_default50"
    inp = {"tool_input": {"command": cmd}}
    try:
        for outcome, left in (("refused", 1), ("success", 0)):
            json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 1}}, open(f, "w"))
            assert g.problems(inp) == [] and json.load(open(f))["quota"]["ccin2p3"] == 0
            if outcome == "refused":
                g.refund(dict(inp, error="Exit code 2\nsite: working copy has uncommitted changes"))
            assert json.load(open(f))["quota"]["ccin2p3"] == left
        # a piped submit exits 0 whatever site said, so no failure event fires: refused up front, unit untouched
        json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 1}}, open(f, "w"))
        for c in ("cd ~/work/FA; " + cmd + " 2>&1 | tail -4", cmd + " | head"):
            assert any("hides the submission's exit status" in x for x in g.problems({"tool_input": {"command": c}}))
        assert json.load(open(f))["quota"]["ccin2p3"] == 1
        assert not any("exit status" in x for x in g.problems({"tool_input": {"command": "set -o pipefail; " + cmd + " | tail"}}))
        # --check and --help submit nothing (B2 replay: nine such commands of the night were refused wrongly)
        for c in ("site submit --help 2>&1 | head -30", cmd.replace(" -- ", " --check -- ") + " 2>&1 | tail -8",
                  "site submit --help | head; " + cmd + " | tail"):
            hit = any("exit status" in x for x in g.problems({"tool_input": {"command": c}}))
            assert hit == c.endswith("| tail"), c
        # an unrelated failure (no `site:` refusal) keeps the unit spent
        json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 1}}, open(f, "w"))
        assert g.problems(inp) == []
        g.refund(dict(inp, error="Exit code 1\nsbatch: error"))
        assert json.load(open(f))["quota"]["ccin2p3"] == 0
        # chains: units of submissions that went through stay spent
        two = cmd + " ; " + cmd.replace("FA scripts", "FA scripts/other_").replace("ccin2p3", "lxplus")
        for chain in (two, cmd + " && site poll FA"):
            json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 1, "lxplus": 1}}, open(f, "w"))
            assert g.problems({"tool_input": {"command": chain}}) == []
            spent = json.load(open(f))["quota"]
            g.refund({"tool_input": {"command": chain}, "error": "Exit code 2\nsite: working copy has uncommitted"})
            assert json.load(open(f))["quota"] == spent, chain
    finally:
        os.environ["HOME"] = old_home or ""
        if old_test is not None:
            os.environ["SUBMIT_TEST"] = old_test


def test_reserve_then_spend():
    """registered as `reserve` + `spend`: PreToolUse holds the unit (a second dry check on the same last unit refuses),
    PostToolUse spends it, a `site:` refusal releases it, a reservation a parallel hook's refusal left unconfirmed
    lapses after RESERVE_TTL, and a chain spends every unit it reserved."""
    import json, time
    home = tempfile.mkdtemp()
    pl = os.path.join(home, ".local", "share", "ccorch", "placement")
    os.makedirs(pl)
    f = os.path.join(pl, "FA.json")
    old_home, old_test = os.environ.get("HOME"), os.environ.get("SUBMIT_TEST")
    os.environ["HOME"] = home
    os.environ.pop("SUBMIT_TEST", None)
    g.RUNS_DB = _db([])
    g.design = lambda *a: []
    g.budget = lambda *a: []
    g.decided_check = lambda *a: []   # the arm departs from decided settings; these tests are about placement
    g._site_data_ok = lambda site, r: (True, "ok")
    g.RESERVE = True
    cmd = "site submit ccin2p3 FA scripts/job_catalog_v3_short.sh --item x -- v4_dimensionless_muon_default50"
    a = {"tool_input": {"command": cmd}, "tool_use_id": "a"}
    b = {"tool_input": {"command": cmd}, "tool_use_id": "b"}
    q = lambda: json.load(open(f))["quota"]
    put = lambda quota: json.dump({"ts": int(time.time()), "quota": quota}, open(f, "w"))
    try:
        put({"ccin2p3": 1})
        assert g.problems(a) == [] and q()["ccin2p3"] == 1            # held, not spent
        assert any(p.startswith("placement:") for p in g.problems(b))  # the held unit is not offered twice
        g.spend(dict(a, hook_event_name="PostToolUse"))
        assert q()["ccin2p3"] == 0 and g._reservations() == []
        put({"ccin2p3": 1})
        assert g.problems(a) == []
        g.spend(dict(a, hook_event_name="PostToolUseFailure", error="Exit code 2\nsite: working copy has uncommitted"))
        assert q()["ccin2p3"] == 1 and g._reservations() == []        # refused by site: released
        assert g.problems(a) == []
        g.spend(dict(a, hook_event_name="PostToolUseFailure", error="Exit code 1\nsbatch: error"))
        assert q()["ccin2p3"] == 0                                     # not a site: refusal: counted as gone
        put({"ccin2p3": 1})
        assert g.problems(a) == []                                     # a parallel hook refuses: no Post event
        r = json.load(open(g._reserved_file()))
        r[0]["ts"] -= g.RESERVE_TTL + 1
        json.dump(r, open(g._reserved_file(), "w"))
        assert g.problems(b) == []                                     # the lapsed reservation is free again
        g.spend(dict(b, hook_event_name="PostToolUse"))
        assert q()["ccin2p3"] == 0
        two = cmd + " ; " + cmd.replace("FA scripts", "FA scripts/other_").replace("ccin2p3", "lxplus")
        put({"ccin2p3": 1, "lxplus": 1})
        c = {"tool_input": {"command": two}, "tool_use_id": "c"}
        assert g.problems(c) == [], g.problems(c)
        g.spend(dict(c, hook_event_name="PostToolUseFailure", error="Exit code 2\nsite: working copy has uncommitted"))
        assert q() == {"ccin2p3": 0, "lxplus": 0}                      # a chain: its submissions may have gone
        g.spend({"tool_input": {"command": "site poll FA"}, "tool_use_id": "d", "hook_event_name": "PostToolUse"})
        assert q() == {"ccin2p3": 0, "lxplus": 0}
    finally:
        g.RESERVE = False
        os.environ["HOME"] = old_home or ""
        if old_test is not None:
            os.environ["SUBMIT_TEST"] = old_test


def test_reserve_concurrent():
    """two processes reserving 50 units each on one site keep all 100 reservations (the placement lock), and a third
    at quota 100 is refused."""
    import json, subprocess, time
    home = tempfile.mkdtemp()
    pl = os.path.join(home, ".local", "share", "ccorch", "placement")
    os.makedirs(pl)
    json.dump({"ts": int(time.time()), "quota": {"ccin2p3": 100}}, open(os.path.join(pl, "FA.json"), "w"))
    code = ("import sys; sys.path.insert(0, %r); import submit_guard as g\n"
            "for i in range(50):\n    assert g._reserve({'tool_use_id': sys.argv[1] + str(i)}, 'FA', 'ccin2p3') == 'ok'\n"
            % os.path.join(ROOT, ".claude", "hooks"))
    env = dict(os.environ, HOME=home)
    ps = [subprocess.Popen([sys.executable, "-c", code, t], env=env) for t in ("a", "b")]
    assert [p.wait() for p in ps] == [0, 0]
    old = os.environ.get("HOME")
    os.environ["HOME"] = home
    try:
        assert len(g._reservations()) == 100
        assert g._reserve({"tool_use_id": "c"}, "FA", "ccin2p3") != "ok"
    finally:
        os.environ["HOME"] = old or ""


if __name__ == "__main__":
    test_arm_recipe(); test_eval_mode_skips_train_recipe_unless_sigma_stage(); test_chained_on_prebuild_passes_without_read(); test_refused_command_keeps_its_pick_unit()
    test_refused_submit_returns_its_pick_unit(); test_reserve_then_spend(); test_reserve_concurrent()
    print("ok")

