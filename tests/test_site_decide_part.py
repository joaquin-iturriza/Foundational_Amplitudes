"""site decide: a covers entry <item>:<part> holds one thing inside an item, the item stays active."""
import importlib.machinery, importlib.util, os, subprocess, sys, tempfile
import pytest

SITE = os.path.expanduser(os.environ.get("SITE_BIN", "~/.local/bin/site"))


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setenv("CCORCH_HOME", tempfile.mkdtemp())
    l = importlib.machinery.SourceFileLoader("site_under_test", SITE)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader(l.name, l))
    l.exec_module(m)
    c = m.ldb()
    c.execute("INSERT INTO items (project,id,title,decision,scope,status,created,updated) VALUES "
              "('FA','kit','kit','D1','s','active',0,0)")
    c.commit()
    monkeypatch.setattr(m, "user_said", lambda q, p: ["2026-12-15T00:00"])
    monkeypatch.setattr(m, "project_of", lambda p: ({}, {}))
    return m


def decide(m, kind, covers, supersedes=None):
    ns = type("A", (), dict(kind=kind, project="FA", quote="q", covers=covers, note=None, supersedes=supersedes))
    m.cmd_decide(ns)


def status(m):
    return m.ldb().execute("SELECT status FROM items WHERE id='kit'").fetchone()[0]


def test_part_hold_keeps_item_active(site):
    decide(site, "hold", "kit:git_history_rewrite")
    assert status(site) == "active"
    assert "holds kit:git_history_rewrite (the item stays active)" in site._part_text(
        "hold", "kit:git_history_rewrite")


def test_bare_hold_holds(site):
    decide(site, "hold", "kit")
    assert status(site) == "held"


def test_unknown_item_part_refused(site):
    with pytest.raises(SystemExit):
        decide(site, "hold", "nope:x")


def test_release_ends_part_hold(site):
    decide(site, "hold", "kit:git_history_rewrite")
    decide(site, "release", "kit:git_history_rewrite")
    n = site.ldb().execute("SELECT COUNT(*) FROM decisions WHERE kind='hold' AND in_force=1").fetchone()[0]
    assert n == 0 and status(site) == "active"


def test_submit_check_refuses_named_part_only(site):
    site.cfg_projects = lambda: {"FA": {"ledger": True}}
    decide(site, "hold", "kit:git_history_rewrite")
    site.part_hold_check("FA", "kit", "run the sweep")            # unrelated work passes
    with pytest.raises(SystemExit):
        site.part_hold_check("FA", "kit", "git history rewrite of numbers")


# --- agent_redesign [63]: whether the user's words set how every run is made
def ledger(m):
    m.cfg_projects = lambda: {"FA": {"ledger": True}}


def record(m, capsys, kind, covers, sets=None, note=None):
    m.cmd_decide(type("A", (), dict(kind=kind, project="FA", quote="q", covers=covers, note=note, supersedes=None, sets=sets)))
    return m.ldb().execute("SELECT covers, note FROM decisions ORDER BY rowid DESC").fetchone(), capsys.readouterr().out


def test_a_setting_holds_for_every_study(site, capsys):
    # D946, "the preprocessing is V/B-U now, not V/B": recorded for loop_r alone on 2026-12-14
    ledger(site)
    for kind, covers, sets in (("scope", "kit", None), ("scope", "kit", "data.target_loop_subtract"),
                               ("prefer", None, "data.target_loop_subtract"), ("approve", "kit", None), ("prefer", None, "none"), ("approve", "kit", "a b")):
        with pytest.raises(SystemExit):
            record(site, capsys, kind, covers, sets)
    assert site.ldb().execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    got, out = record(site, capsys, "scope", "every study: the loop target is V/B - U", "data.target_loop_subtract", "x")
    assert got == ("every study: the loop target is V/B - U", "sets data.target_loop_subtract: x") and "its row" in out


def test_what_sets_nothing_keeps_its_covers_and_says_so(site, capsys):
    ledger(site)
    got, out = record(site, capsys, "prefer", "kit", "none")
    assert got == ("kit", "sets none") and "Holds for kit; sets no run setting" in out
    got, out = record(site, capsys, "approve", "kit", "training.optimizer")       # D685: approval that sets a default
    assert got == ("kit", "sets training.optimizer")


def test_hold_and_projects_without_a_ledger_as_before(site, capsys):
    site.cfg_projects = lambda: {"FA": {}}
    got, out = record(site, capsys, "scope", "kit")
    assert got == ("kit", None) and "Holds" not in out
    ledger(site)
    got, out = record(site, capsys, "hold", "kit")
    assert got == ("kit", None) and "kit now held" in out


def test_part_text_only_of_holds(site):
    assert site._part_text("scope", "every study: x") == "" and "releases kit:a" in site._part_text("release", "kit:a")
