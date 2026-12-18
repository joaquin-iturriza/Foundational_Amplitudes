"""Plan cases cut from kept test files when tools/plan.py was retired (design H12, 2026-12-18); history, not run."""


# ---- from tests/test_lab_route.py
def test_run_event_gets_the_lab_route():
    r = plan.lab_route({"id": "x"}, [("E1", None, "E1  11-24 01:15 FA RUN x FA-ccin2p3-b77878e1:FAILED ended"),
                                     ("E2", None, "E2  11-24 01:15 FA DONE x batch ended")])
    assert "labllm.py triage FA-ccin2p3-b77878e1 --event E1" in r and "E2" not in r

def test_no_run_event_no_route():
    assert plan.lab_route({"id": "x"}, [("E2", None, "E2  11-24 01:15 FA DONE x batch ended")]) == ""



# ---- from tests/test_check_harms.py
def _plan():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plan
    return plan

def test_repeat_ask_padded_reask_refused():
    """The harm: an answered question asked again, here with a paragraph of context in front of it (the form an
    agent's re-ask takes). 7711a8652 asked overlap both ways when one ask is under half the other's length; that
    passes this padded re-ask (the long one's words are not 60% inside the short one), so the rule stays as it was.
    The 5 refusals it would have let through (tests/fixtures/check_misfires/repeat_ask.json: 2026-11-01, 11-09,
    11-17, 12-09, 12-13) were new questions on the answered one's subject; they stay refused (not fixed)."""
    P = _plan()
    rec = {x["ts"]: x for x in _misfires("repeat_ask")}
    same = rec["2026-11-12T03:33"]
    assert same["old"] == same["new"] and P.repeat_ask(same["old"], same["new"])
    padded = ("Since your answer the legends of the scaling figures were found missing twice more, on the "
              "catalogue comparison and on the transfer curves, and the main session again sent both without "
              "looking at them; the claudemd-keeper flagged the rule as the cause in its last pass. Three figures went out with unnamed "
              "curves this week (hp_defaults learning-rate sensitivity, critical batch pilot, zng collaboration "
              "context), each resent later with its legend fixed, costing a second message apiece. " + same["old"])
    assert len(P.words(padded)) > 2 * len(P.words(same["old"]))
    assert P.repeat_ask(same["old"], padded)
    for ts in ("2026-11-01T03:43", "2026-11-09T23:39", "2026-11-17T15:31", "2026-12-09T00:15", "2026-12-13T17:06"):
        assert P.repeat_ask(rec[ts]["old"], rec[ts]["new"]), ts

def _stall_gate(tmp_path, owner_mode):
    import test_plan_status as TPS
    env = dict(TPS.world(tmp_path), PLAN_OWNER_MODE=owner_mode)
    r = subprocess.run([sys.executable, os.path.join(HOOKS, "plan_check.py")], input="{}", env=env,
                       capture_output=True, text=True)
    return r.returncode, r.stderr



# ---- from tests/test_kit_forbidden.py
def test_plan_write_guard():
    import importlib.util
    spec = importlib.util.spec_from_file_location("plan_t", os.path.join(ROOT, "tools", "plan.py"))
    pl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pl)
    pl.PLAN_FILE = os.path.join(D, "plan.yaml")
    open(pl.PLAN_FILE, "w").write("a: 1\n")
    pl._kit_guard("a: 1\nb: ordinary 12.5\n")
    try:
        pl._kit_guard("a: 1\nb: %s\n" % SECRET)
    except SystemExit as e:
        assert "line(s) 2" in str(e) and SECRET not in str(e)
    else:
        raise AssertionError("not refused")



# ---- from tests/test_supervisor_c.py
def test_c4_plan_target():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "plan"))
        pf = os.path.join(d, "plan", "plan.yaml")
        open(pf, "w").write("entries:\n- id: gen\n  status: running\n  title: gen\n")
        env = dict(os.environ, PLAN_TEST="1", PLAN_ROOT=d, PLAN_FILE=pf)
        plan = lambda *a: subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plan.py")] + list(a), env=env,
                                         capture_output=True, text=True)
        assert plan("target-check", "gen", "--jobs", "3").returncode == 0           # 3 jobs: passes
        r = plan("target-check", "gen", "--jobs", "10")
        assert r.returncode == 1 and "needs a wall-time target" in r.stdout, r     # 10 jobs: refused
        assert plan("target", "gen", "--batch", "catalog_v4_w3", "--wall", "4", "--jobs", "10").returncode == 0
        assert plan("target-check", "gen", "--jobs", "10").returncode == 0
        t = json.loads(plan("targets", "--json").stdout)
        assert t[0]["batch"] == "catalog_v4_w3" and t[0]["wall_h"] == 4.0 and t[0]["entry"] == "gen" and t[0]["start_ts"]
        assert plan("collection", "gen", "--job", "scripts/job_catalog_v3_short.sh").returncode == 0
        assert json.loads(plan("collections", "--json").stdout)[0]["job"] == "scripts/job_catalog_v3_short.sh"
    print("[C4 plan] target-check: 3 jobs pass, 10 refused until `plan target`; targets and collections listed")

