"""site decide: a covers entry <item>:<part> holds one thing inside an item, the item stays active."""
import importlib.machinery, importlib.util, os, subprocess, sys, tempfile
import pytest

SITE = os.path.expanduser("~/.local/bin/site")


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
