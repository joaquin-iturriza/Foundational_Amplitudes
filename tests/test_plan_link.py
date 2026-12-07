"""plan unlinked lists a covers clause of an approve decision with no plan link; plan link clears it (D828 replay)."""
import argparse, os, sqlite3, sys, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COVERS = "loop_r: the plan,and the one-loop transfer study redone on the new target; two-loop K a later step"


def test_d828(tmp_path):
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=str(tmp_path), PLAN_OWNER_MODE="1")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import importlib, plan
    plan = importlib.reload(plan)
    os.makedirs(tmp_path / "plan")
    yaml.safe_dump({"entries": [{"id": "ent", "status": "running", "next": {1: "A"}}],
                    "migrated_at": "2026-10-01T00:00:00+00:00"}, open(tmp_path / "plan" / "plan.yaml", "w"))
    c = sqlite3.connect(str(tmp_path / "runs.db"))
    c.execute("CREATE TABLE decisions (id, project, kind, in_force, covers, said_at, quote)")
    c.execute("INSERT INTO decisions VALUES ('D828', ?, 'approve', 1, ?, '2026-12-05T00:41', 'q')", (plan.PROJECT, COVERS))
    c.commit()
    plan.RUNS_DB = str(tmp_path / "runs.db")
    assert "two-loop K a later step" in [x[2] for x in plan.unlinked("2026-12-01")]
    plan.cmd_link(argparse.Namespace(decision="D828", clause="two-loop K a later step", entry="ent", step=12,
                                     done=None, none=None))
    assert "two-loop K a later step" not in [x[2] for x in plan.unlinked("2026-12-01")]
    assert len(plan.unlinked()) == 2
