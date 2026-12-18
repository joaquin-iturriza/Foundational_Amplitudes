"""plan redact: a value is replaced in every string of the plan (nested records too), the original is kept in the
originals file, and a second run changes nothing. Scratch plan only."""
import importlib, json, os, sys, tempfile
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_redact():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "plan"))
    e = dict(id="e1", title="t", question="q", status="running", next="slope 9.876 here",
             designs=[{"at": "x", "prior": "fit 9.876 L^2", "seeds": "none"}])
    yaml.safe_dump({"entries": [e]}, open(os.path.join(d, "plan", "plan.yaml"), "w"))
    open(os.path.join(d, "plan", ".state.json"), "w").write("{}")
    pats = os.path.join(d, "pats.json")
    json.dump([[r"9\.876", "(value elsewhere)"]], open(pats, "w"))
    os.environ.update(PLAN_TEST="1", PLAN_ROOT=d, PLAN_EVENTS_CMD="true")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import plan
    plan = importlib.reload(plan)
    plan.main(["redact", "--patterns", pats, "--why", "test"])
    text = open(os.path.join(d, "plan", "plan.yaml")).read()
    assert "9.876" not in text and text.count("(value elsewhere)") == 2
    orig = json.load(open(pats + ".originals.json"))
    assert len(orig[0]["hits"]) == 2 and "9.876" in orig[0]["hits"][0]["old"]
    plan.main(["redact", "--patterns", pats, "--why", "again"])
    assert json.load(open(pats + ".originals.json"))[1]["hits"] == []


if __name__ == "__main__":
    test_redact()
    print("ok")
