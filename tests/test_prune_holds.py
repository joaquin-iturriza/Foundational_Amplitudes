"""Prune holds after the plan (design H11, plan/design_2026-12.txt): glob holds come from the run registry through
CCORCH_HOLDS (`site run` / `site submit` export it, read on the laptop at each command), word holds from the not-done
sections, with the word classes skipped when the site's STUDIES.md is not the laptop's. No test reaches a site.

  P1  a sweep started by `site run --item X` in a checkout whose STUDIES.md lacks X's section is held
  P2  CCORCH_HOLDS missing -> raises; 7 h old -> raises (prune.py main, prune_copies, cc_move_select all go through it)
  P3  prune_copies.py holds a matching model
  P4  a prediction dir named only in a not-done section's text is kept
  P5  a STUDIES.md blob that differs from the laptop's -> the word classes are skipped
  P6  a study done in its section but open in the frozen plan -> prunable; not done -> held; a `- runs:` line holds
  P7  the other projects' `site run` and `site submit` unchanged (against the pre-H11 site)
  P9  repo-reviewer finding 7 on cff4a5fa5: a site's STUDIES.md behind the laptop's no longer skips the word classes:
      words_delta gives the laptop's words the site's copy lacks (a reopened study brings its frozen plan words);
      delete_debris on a checkout at that base keeps a pred dir only the laptop's section names; a copy at neither
      blob still skips; `site run --item '*'` passes base_blob and extra (over WORDS_EXTRA_MAX left out), a work
      run asks no site; prune_site.sh exits 1 on a skipped preds class (one MAINTAIN event)
  P10 repo-reviewer finding 1 (H review): a not-done section on the laptop holds its done item's --match and its
      `- runs:` globs on a site whose checkout lags; a `*` hold gives way to the study's runs: line, else holds every
      run and prune_site.sh exits 1; the laptop's sections unread -> the tools refuse
  P11 finding 2: `site submit` of a word-reading job script passes the words the site lacks (finding 3: a command that
      reads no words asks no site, in P9)
Run:  .venv-cpu/bin/python -m pytest tests/test_prune_holds.py
"""
import _tmpdir  # noqa: F401
import argparse, contextlib, io, json, os, subprocess, sys, time
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "sweep")); sys.path.insert(0, os.path.join(ROOT, "tools"))
import prune                                       # noqa: E402
from test_run_done_waiter import load_site         # noqa: E402
from test_delete_debris import _tree, holds_env as dd_holds, TOOL as DD   # noqa: E402

BIN = os.path.expanduser("~/.local/bin")
OLD_SITE = os.path.join(BIN, "site.bak-20261218-H11")


def repo(tmp, monkeypatch, plan="entries: []\n", studies="# Studies\n", holds=(), age_h=0.0, blob=None):
    """a checkout with STUDIES.md and the frozen plan, and the CCORCH_HOLDS `site` would pass"""
    os.makedirs(os.path.join(tmp, "plan"), exist_ok=True)
    open(os.path.join(tmp, "plan", "plan.yaml"), "w").write(plan)
    open(os.path.join(tmp, "STUDIES.md"), "w").write(studies)
    monkeypatch.setattr(prune, "REPO", str(tmp))
    env = json.dumps({"ts": time.time() - age_h * 3600, "holds": [list(h) for h in holds],
                      "studies_blob": blob or prune.git_blob(os.path.join(tmp, "STUDIES.md"))})
    monkeypatch.setenv("CCORCH_HOLDS", env)
    return env


def no_site(*a, **k):
    raise AssertionError("a test reached for a site")


@pytest.fixture
def site(tmp_path, monkeypatch):
    """the current site on a scratch registry, with a local FA checkout whose committed STUDIES.md lacks X"""
    m = load_site(str(tmp_path / "reg"))
    os.makedirs(m.HOME, exist_ok=True)
    m.run_ssh = m.rank_sites = m.ensure_gate = m.check_not_stale = no_site
    wc = tmp_path / "wc"
    wc.mkdir()
    (wc / "STUDIES.md").write_text("# Studies\n\n## other: o\n\n- status: running\n")
    subprocess.run("git init -q && git add STUDIES.md && git -c user.name=t -c user.email=t@t commit -qm x",
                   shell=True, cwd=wc, check=True)
    cfg = m.cfg_projects()
    cfg = {k: dict(v) for k, v in cfg.items()}
    cfg["FA"]["local"] = str(wc)
    cfg["FA"]["holds_sections_cmd"] = "%s %s section-holds --repo ." % (sys.executable, os.path.join(ROOT, "sweep",
                                                                                                    "prune.py"))
    monkeypatch.setattr(m, "cfg_projects", lambda: cfg)
    c = m.ldb()
    for iid, st, match in (("X", "active", "newsw_*"), ("H", "held", "heldsw_*,h2_*"), ("D", "done", "donesw_*")):
        c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES (?,?,?,?,?,?,?,?)",
                  ("FA", iid, iid, "D1", match, st, 1, 1))
    c.commit()
    m.ensure_gate = lambda sc: None
    return m, wc


def run_check(m, project, *, item=None, site_name="jeanzay", cmd=("ls", "runs")):
    a = argparse.Namespace(site=site_name, project=project, cmd=["--"] + list(cmd), quote=False, check=True,
                           item=item, allow_stale=False, job=False, recurring=False, timeout=120)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m.cmd_run(a)
    return buf.getvalue()


def holds_of(inner):
    import shlex
    tok = next(t for t in shlex.split(inner.split(" && ")[1]) if t.startswith("CCORCH_HOLDS="))
    return json.loads(tok.split("=", 1)[1])


def test_P1_new_study_held_through_registry(site, tmp_path, monkeypatch):
    m, wc = site
    h = holds_of(run_check(m, "FA", item=["X"]))
    assert sorted(map(tuple, h["holds"])) == [("H", "h2_*"), ("H", "heldsw_*"), ("X", "newsw_*")]
    assert abs(h["ts"] - time.time()) < 60
    assert h["studies_blob"] == prune.git_blob(str(wc / "STUDIES.md"))
    # the site checkout's STUDIES.md has no section X and the frozen plan no entry X: still held
    co = tmp_path / "co"
    co.mkdir()
    repo(str(co), monkeypatch, studies="# Studies\n")
    monkeypatch.setenv("CCORCH_HOLDS", json.dumps(h))
    holds = prune.open_holds()
    monkeypatch.setattr(prune.siteconf, "PROJECT_DIR", str(co))
    (co / "runs" / "newsw_a" / "trial_0001").mkdir(parents=True)
    assert prune.plan_sweep("newsw_a", {}, set(), False, holds=holds) is None


def test_P2_missing_or_stale_holds_raise(tmp_path, monkeypatch):
    repo(str(tmp_path), monkeypatch)
    prune.open_holds()
    monkeypatch.delenv("CCORCH_HOLDS")
    with pytest.raises(RuntimeError, match="not set"):
        prune.open_holds()
    repo(str(tmp_path), monkeypatch, age_h=7)
    with pytest.raises(RuntimeError, match="7.0 h ago"):
        prune.open_holds()
    with pytest.raises(RuntimeError):
        prune.words_current()
    # prune.py itself: no holds, nothing deleted (it raises before walking any sweep)
    monkeypatch.delenv("CCORCH_HOLDS")
    monkeypatch.setattr(sys, "argv", ["prune.py", "--apply"])
    sys.modules["rebalance"] = type(sys)("rebalance")
    sys.modules["rebalance"]._queue = lambda: {}
    monkeypatch.setattr(prune, "live_dags", lambda: frozenset())
    monkeypatch.setattr(prune, "parents", lambda: set())
    monkeypatch.setattr(prune, "delta_runs", lambda: set())
    monkeypatch.setattr(prune, "plan_sweep", no_site)
    try:
        with pytest.raises(RuntimeError, match="not set"):
            prune.main()
    finally:
        del sys.modules["rebalance"]


def _copies(root, sweep):
    for n, v in ((1, 1.0), (2, 2.0)):
        td = root / sweep / ("trial_%d" % n)
        (td / "models").mkdir(parents=True)
        (td / "models" / "model_run1.pt").write_text("x")
        (td / "config.yaml").write_text("training: {iterations: 5}\n")
        (td / "out_1.log").write_text("val_loss_no_reg: %s\n" % v)
        old = time.time() - 86400
        for f in (td / "models" / "model_run1.pt", td / "config.yaml", td / "out_1.log"):
            os.utime(f, (old, old))


def test_P3_prune_copies_holds_matching_model(tmp_path, monkeypatch, capsys):
    import prune_copies
    root = tmp_path / "runs_from_lxplus"
    _copies(root, "heldsw_a"); _copies(root, "free_a")
    repo(str(tmp_path), monkeypatch, holds=[("H", "heldsw_*")])
    monkeypatch.setattr(prune_copies, "referenced", lambda: set())
    monkeypatch.setattr(sys, "argv", ["prune_copies", str(root), "--apply"])
    prune_copies.main()
    assert (root / "heldsw_a" / "trial_2" / "models" / "model_run1.pt").exists()      # not the best, but held
    assert not (root / "free_a" / "trial_2" / "models" / "model_run1.pt").exists()
    assert "held by open study" in capsys.readouterr().out
    monkeypatch.delenv("CCORCH_HOLDS")
    with pytest.raises(RuntimeError):
        prune_copies.main()


def _pred_dirs(s):
    old = time.time() - 10 * 86400
    for n in ("zz_v4_short_armsection", "zz_v4_short_armfree"):
        d = os.path.join(s, n)
        os.makedirs(d)
        open(os.path.join(d, "p.npz"), "wb").write(b"\0" * 100)
        for x in (os.path.join(d, "p.npz"), d):
            os.utime(x, (old, old))


def _dd(t, s, p, b, studies, blob=None):
    st = os.path.join(t, "STUDIES.md")
    open(st, "w").write(studies)
    plan = os.path.join(t, "plan.yaml")
    open(plan, "w").write("entries: []\n")
    env = dict(os.environ, SCRATCH=s, PROJECT_DIR=p, PATH=b + os.pathsep + os.environ["PATH"], USER="x",
               CCORCH_HOLDS=dd_holds(st, blob))
    return subprocess.run([sys.executable, DD, "--manifest", os.path.join(t, "m.tsv"), "--studies", st, "--plan", plan,
                           "--classes", "preds"], env=env, capture_output=True, text=True, check=True).stdout


SECTION = "# Studies\n\n## s1: t\n\n- status: held\n- next steps:\n  - [1] read zz_v4_short_armsection's preds\n"


def test_P4_pred_dir_named_by_section_kept(tmp_path):
    t = str(tmp_path)
    s, p, b = _tree(t)
    _pred_dirs(s)
    out = _dd(t, s, p, b, SECTION)
    assert os.path.isdir(os.path.join(s, "zz_v4_short_armsection")), out
    assert not os.path.isdir(os.path.join(s, "zz_v4_short_armfree")), out
    assert "KEPT preds zz_v4_short_armsection: named by an open study's open work" in out


def test_P5_blob_differs_word_classes_skipped(tmp_path):
    t = str(tmp_path)
    s, p, b = _tree(t)
    _pred_dirs(s)
    out = _dd(t, s, p, b, SECTION, blob="0" * 40)
    assert "SKIPPED preds: STUDIES.md here" in out, out
    assert os.path.isdir(os.path.join(s, "zz_v4_short_armfree")), out       # nothing of the class deleted
    assert "deleted preds" not in out


def test_P6_done_in_section_is_prunable(tmp_path, monkeypatch):
    plan = ("entries:\n- {id: fin, status: running, match: 'fin_*'}\n- {id: still, status: held, match: 'still_*'}\n"
            "- {id: gone, status: running, match: 'gone_*'}\n")
    studies = ("# Studies\n\n## fin: f\n\n- status: done (2026-12-18)\n- runs: fin_extra_*\n\n"
               "## still: s\n\n- status: running\n- runs: `still2_*`, still3_*\n")
    repo(str(tmp_path), monkeypatch, plan=plan, studies=studies)
    holds = prune.open_holds()
    ids = {g: i for i, g in holds}
    assert "fin_*" not in ids and "fin_extra_*" not in ids              # done in its section: D19 applies again
    assert ids["still_*"] == "still" and ids["still2_*"] == "still" and ids["still3_*"] == "still"
    assert ids["gone_*"] == "gone"                                      # no section of its id: the frozen entry holds
    w = prune.open_words()
    assert "fin" not in w and "still" in w and "gone" in w


def test_P7_other_projects_unchanged(site, monkeypatch):
    m, _ = site
    old = load_site(m.HOME)
    old_loader = __import__("importlib.machinery").machinery.SourceFileLoader("site_old", OLD_SITE)
    import importlib.util
    om = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_old", old_loader))
    old_loader.exec_module(om)
    om.HOME, om.DB = m.HOME, m.DB
    om.run_ssh = om.rank_sites = om.check_not_stale = no_site
    om.ensure_gate = lambda sc: None
    monkeypatch.setattr(om, "cfg_projects", m.cfg_projects)
    for proj, st in (("finml", "ccin2p3"), ("likelihoods", "lxplus")):
        assert run_check(m, proj, site_name=st) == run_check(om, proj, site_name=st)
    assert "CCORCH_HOLDS" not in run_check(m, "finml", site_name="ccin2p3")
    assert m.holds_env("finml").startswith('{"ts":') and json.loads(m.holds_env("finml"))["holds"] == []
    # site submit: the FA gate line gains CCORCH_HOLDS, the other projects' inner command is built as before
    src = open(os.path.join(BIN, "site")).read()
    assert "CCORCH_WORK=%s CCORCH_HOLDS=%s; %s%s; %s%s%s" in src
    del old


def submit_inner(m, project, site_name, item, job="scripts/job_probe.sh"):
    """`site submit --no-sync`, the command it would send to the site captured (the stub answers with a job id);
    the header read and the deployed commit stubbed; nothing reaches a site"""
    hdr = "#!/bin/bash\n#SBATCH --time=01:00:00\n#SBATCH --cpus-per-task=1\n"
    sent = []
    def ssh(sc, cmd, timeout=None, **k):
        if cmd.startswith("sed -n '1,60p'"):
            return 0, hdr
        sent.append(cmd)
        return 0, "12345\n"
    m.run_ssh = ssh
    m.deployed_sha = lambda *a, **k: "abc1234567"
    m.disk_check = lambda *a, **k: None
    m.check_not_stale = lambda *a, **k: None
    m.record_gate = lambda project, site, out: out
    argv = ["site", "submit", "--no-sync", "--allow-unfit", site_name, project, job,
            "--yes"] + (["--item", item] if item else [])
    old = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            m.main()
    finally:
        sys.argv = old
    assert len(sent) == 1, sent
    return sent[0]


def test_P7_submit(site, monkeypatch):
    import importlib.util, re, shlex
    m, _ = site
    ld = __import__("importlib.machinery").machinery.SourceFileLoader("site_old", OLD_SITE)
    om = importlib.util.module_from_spec(importlib.util.spec_from_loader("site_old", ld))
    ld.exec_module(om)
    om.HOME, om.DB = m.HOME, m.DB
    om.rank_sites = no_site
    om.ensure_gate = lambda sc: None
    monkeypatch.setattr(om, "cfg_projects", m.cfg_projects)
    new = submit_inner(m, "FA", "jeanzay", "X")
    tok = next(t for t in shlex.split(new.split(";", 1)[0]) if t.startswith("CCORCH_HOLDS="))
    h = json.loads(tok.split("=", 1)[1])
    assert ("X", "newsw_*") in map(tuple, h["holds"]) and ("H", "heldsw_*") in map(tuple, h["holds"])
    assert not any(i == "D" for i, _ in h["holds"])
    strip = lambda s: re.sub(r"FA-jeanzay-[0-9a-f]{8}|finml-ccin2p3-[0-9a-f]{8}", "RID", s)
    assert strip(new.replace(" CCORCH_HOLDS=" + shlex.quote(tok.split("=", 1)[1]), "")) == \
        strip(submit_inner(om, "FA", "jeanzay", "X"))
    assert strip(submit_inner(m, "finml", "ccin2p3", None)) == strip(submit_inner(om, "finml", "ccin2p3", None))
    assert "CCORCH_HOLDS" not in submit_inner(m, "finml", "ccin2p3", None)


def test_P8_path_globs_hold_their_family(tmp_path, monkeypatch):
    """repo-reviewer finding 1: item globs written as paths (draft_rewrite `runs/tp*_rerun`, catalog_norm
    `runs/catalog_norm/*`) hold the family they name"""
    repo(str(tmp_path), monkeypatch, holds=[("d", "runs/tp*_rerun"), ("c", "runs/catalog_norm/*"),
                                            ("v", "catalog_v3_short/baseline_*"), ("x", "plain_*")])
    import fnmatch
    holds = prune.open_holds()
    held = lambda n: [i for i, g in holds if fnmatch.fnmatchcase(n, g)]
    assert held("tp3_rerun") == ["d"] and held("catalog_norm") == ["c"] and held("catalog_v3_short") == ["v"]
    assert held("plain_a") == ["x"] and held("catalog_norm_short") == []


def test_P9_lagging_copy_reads_the_laptops_words(tmp_path, monkeypatch):
    base = "# Studies\n\n## s1: t\n\n- status: held\n- next steps:\n  - [1] x\n\n## re: r\n\n- status: done\n"
    head = SECTION + "\n## re: r\n\n- status: running\n\n## new: n\n\n- status: running\n- next: zz_v4_short_armnew\n"
    plan = os.path.join(str(tmp_path), "plan.yaml")
    open(plan, "w").write("entries:\n- {id: re, status: running, title: planword_re}\n- {id: s1, status: held}\n")
    d = prune.words_delta(head, base, plan)
    assert "zz_v4_short_armsection" in d["s1"] and "armnew" not in str(d.get("s1")) and "zz_v4_short_armnew" in d["new"]
    assert "planword_re" in d["re"]                                     # reopened: its frozen plan words come along
    assert prune.words_delta(base, base, plan) == {}
    # delete_debris on a site checkout at base, the laptop at head
    t = str(tmp_path)
    s, p, b = _tree(t)
    _pred_dirs(s)
    st = os.path.join(t, "STUDIES.md")
    open(st, "w").write(base)
    open(os.path.join(t, "plan2.yaml"), "w").write("entries: []\n")
    hb = lambda txt: prune.git_blob(_w(t, "h.md", txt))
    holds = lambda **k: json.dumps(dict({"ts": time.time(), "holds": [], "studies_blob": hb(head)}, **k))
    run = lambda h: subprocess.run([sys.executable, DD, "--manifest", os.path.join(t, "m.tsv"), "--studies", st, "--plan",
                                    os.path.join(t, "plan2.yaml"), "--classes", "preds"], capture_output=True, text=True,
                                   check=True, env=dict(os.environ, SCRATCH=s, PROJECT_DIR=p, USER="x", CCORCH_HOLDS=h,
                                                        PATH=b + os.pathsep + os.environ["PATH"])).stdout
    out = run(holds(base_blob=hb(base) + "0", extra=d))                 # a copy at neither blob: skipped, as before
    assert "SKIPPED preds" in out and os.path.isdir(os.path.join(s, "zz_v4_short_armfree")), out
    out = run(holds(base_blob=hb(base), extra=d))
    assert "SKIPPED" not in out and os.path.isdir(os.path.join(s, "zz_v4_short_armsection")), out
    assert not os.path.isdir(os.path.join(s, "zz_v4_short_armfree")), out


def _w(t, name, text):
    f = os.path.join(t, name)
    open(f, "w").write(text)
    return f


def test_P9_site_run_passes_the_words_the_site_lacks(site, monkeypatch):
    m, wc = site
    cfg = m.cfg_projects()
    cfg["FA"]["holds_words_cmd"] = "words"
    asked = []
    monkeypatch.setattr(m, "deployed_sha", lambda *a: asked.append(a) or "abc1234567")
    got = {"base_blob": "b" * 40, "extra": {"new": ["zz_v4_short_armnew"]}}
    real = m._run_local
    monkeypatch.setattr(m, "_run_local", lambda cmd, cwd, t: (0, "x\n" + json.dumps(got)) if cmd == "words --base abc1234567"
                        else real(cmd, cwd, t) if "section-holds" in cmd else (1, "no"))
    dd = ("python", "tools/delete_debris.py", "--classes", "preds")
    h = holds_of(run_check(m, "FA", item=["*"], cmd=dd))
    assert h["base_blob"] == "b" * 40 and h["extra"] == got["extra"] and len(asked) == 1
    h = holds_of(run_check(m, "FA", item=["X"]))                        # work that reads no words: no site asked
    assert "extra" not in h and len(asked) == 1
    # finding 3 (H review): upkeep that reads no words (disk_watch, feed_capped) asks no site either
    h = holds_of(run_check(m, "FA", item=["*"], cmd=("python", "scripts/disk_watch.py")))
    assert "extra" not in h and len(asked) == 1
    got["extra"] = {"new": ["w%06d" % i for i in range(m.WORDS_EXTRA_MAX // 8)]}
    h = holds_of(run_check(m, "FA", item=["*"], cmd=dd))                # too big for one ssh argument: left out
    assert "extra" not in h and "base_blob" not in h


def test_P9_prune_site_skipped_preds_exits_1(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "site").write_text("#!/bin/bash\necho 'SUMMARY ccin2p3 applied: 0 sweeps'\n"
                            "echo 'SUMMARY preds: SKIPPED preds: STUDIES.md here (x) is neither'\nexit 0\n")
    os.chmod(b / "site", 0o755)
    env = dict(os.environ, PATH=str(b) + os.pathsep + os.environ["PATH"], HOME=str(tmp_path))
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "prune_site.sh"), "ccin2p3"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 1 and "preds class was skipped on ccin2p3" in r.stdout, (r.returncode, r.stdout, r.stderr)
    (b / "site").write_text("#!/bin/bash\necho 'SUMMARY preds: deleted 0.1 GiB'\nexit 0\n")
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "prune_site.sh"), "ccin2p3"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_P10_open_section_holds_a_done_item(site, tmp_path, monkeypatch, capsys):
    """repo-reviewer finding 1 (H review): a study whose section is open on the laptop but whose item is done
    (finetune_mechanism, hp_defaults) is held, on a site whose checkout lags (section absent there, or done there); its
    item's --match and its `- runs:` line both hold; a done section releases it (D19); an item --match `*` holds every
    run and says so unless the section names its runs; the laptop's sections unread -> the tools refuse"""
    m, wc = site
    c = m.ldb()
    for iid, match in (("D2", "d2sw_*"), ("ALL", "*"), ("ALL2", "*")):
        c.execute("INSERT INTO items (project,id,title,decision,match,status,created,updated) VALUES (?,?,?,?,?,?,?,?)",
                  ("FA", iid, iid, "D1", match, "done", 1, 1))
    c.commit()
    (wc / "STUDIES.md").write_text("# Studies\n\n## D2: d\n\n- runs: d2read_*\n- status: running\n- x:\n## not a heading\n"
                                   "\n## D: done one\n\n- status: done (2026-12-18)\n\n## ALL: a\n\n- status: running\n"
                                   "\n## ALL2: b\n\n- runs: hpd_*\n- status: running\n")
    subprocess.run("git add STUDIES.md && git -c user.name=t -c user.email=t@t commit -qm y", shell=True, cwd=wc,
                   check=True)
    h = holds_of(run_check(m, "FA", item=["X"]))
    got = set(map(tuple, h["holds"]))
    assert {("D2", "d2sw_*"), ("D2", "d2read_*"), ("ALL", "*"), ("ALL2", "*"), ("ALL2", "hpd_*")} <= got, got
    assert not any(i == "D" for i, _ in got) and "holds_incomplete" not in h        # done section, done item: D19
    co = tmp_path / "co"
    co.mkdir()
    for lag in ("# Studies\n", "# Studies\n\n## D2: d\n\n- status: done\n"):    # absent there, or done there
        repo(str(co), monkeypatch, studies=lag)
        monkeypatch.setenv("CCORCH_HOLDS", json.dumps(h))
        holds = prune.open_holds()
        ids = {}
        for i, g in holds:
            ids.setdefault(g, set()).add(i)
        assert ids["d2sw_*"] == {"D2"} and ids["d2read_*"] == {"D2"}
        assert ids["*"] == {"ALL"} and ids["hpd_*"] == {"ALL2"}                    # ALL2's `*` gave way to its runs
        assert "SUMMARY holds: ALL holds every run" in capsys.readouterr().out
        monkeypatch.setattr(prune.siteconf, "PROJECT_DIR", str(co))
        (co / "runs" / "d2sw_a" / "trial_0001").mkdir(parents=True, exist_ok=True)
        assert prune.plan_sweep("d2sw_a", {}, set(), False, holds=holds) is None
    # the laptop's sections not read: the tools refuse, never a prune with fewer holds
    cfg = m.cfg_projects()
    cfg["FA"]["holds_sections_cmd"] = "false"
    h = holds_of(run_check(m, "FA", item=["X"]))
    assert "holds_incomplete" in h
    monkeypatch.setenv("CCORCH_HOLDS", json.dumps(h))
    with pytest.raises(RuntimeError, match="incomplete"):
        prune.open_holds()


def test_P10_prune_site_hold_of_every_run_exits_1(tmp_path):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "site").write_text("#!/bin/bash\necho 'SUMMARY holds: hp_defaults holds every run (a --match or runs: glob "
                            "matching every name): nothing is pruned'\necho 'SUMMARY jeanzay applied: 0 sweeps'\nexit 0\n")
    os.chmod(b / "site", 0o755)
    env = dict(os.environ, PATH=str(b) + os.pathsep + os.environ["PATH"], HOME=str(tmp_path))
    r = subprocess.run(["bash", os.path.join(ROOT, "scripts", "prune_site.sh"), "jeanzay"], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 1 and "a study holds every run" in r.stdout, (r.returncode, r.stdout, r.stderr)


def test_P11_submit_of_a_word_reader_passes_the_words(site, monkeypatch):
    """repo-reviewer finding 2 (H review): `site submit` of a job script that runs a word-reading tool (job_delete_debris.sh,
    job_ccdisk_d556.sh, job_cc_cache_census.sh; submitted under a study's item, as `site submit` refuses '*') passes the
    words the site lacks, as `site run` does; another job script asks no site for them"""
    import shlex
    m, wc = site
    cfg = m.cfg_projects()
    cfg["FA"]["holds_words_cmd"] = "words"
    got = {"base_blob": "b" * 40, "extra": {"new": ["zz_v4_short_armnew"]}}
    real = m._run_local
    monkeypatch.setattr(m, "_run_local", lambda cmd, cwd, t: (0, json.dumps(got)) if cmd == "words --base abc1234567"
                        else real(cmd, cwd, t))
    (wc / "scripts").mkdir()
    (wc / "scripts" / "job_probe.sh").write_text("#!/bin/bash\necho probe\n")
    (wc / "scripts" / "job_delete_debris.sh").write_text("#!/bin/bash\npython tools/delete_debris.py --manifest m\n")
    for name, reads in (("job_delete_debris.sh", True), ("job_probe.sh", False)):
        sent = submit_inner(m, "FA", "jeanzay", "X", job="scripts/" + name)
        tok = next(t for t in shlex.split(sent.split(";", 1)[0]) if t.startswith("CCORCH_HOLDS="))
        h = json.loads(tok.split("=", 1)[1])
        assert (h.get("extra") == got["extra"]) is reads, (name, h)



def test_P12_a_hash_line_inside_a_section_does_not_cut_it():
    """repo-reviewer finding 9 (H review): only a `## <id>:` heading starts a section; a `## ` line inside one (a quoted
    heading, a note) leaves its later fields in it; the sections round-trip as before for real headings"""
    text = ("# Studies\n\n## a: t\n\n- folder: x\n## quoted markdown heading\n- status: running\n- runs: a_*\n"
            "\n## b.c-2: u\n\n- status: done\n")
    s = prune.sections_text(text)
    assert sorted(s) == ["a", "b.c-2"] and s["a"]["runs"] == ["a_*"] and not s["a"]["done"] and s["b.c-2"]["done"]
    assert s["a"]["text"] == "a: t\n\n- folder: x\n## quoted markdown heading\n- status: running\n- runs: a_*\n"
    import studies_index
    assert [i for i, _ in studies_index.sections(text)] == ["a", "b.c-2"]
