"""kit44_read.label(): the design's four outcomes, and main() on made-up collections."""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_benchmark"))
import kit44_read as k  # noqa: E402


def coll(arms):   # {arm: error along the top}; 1e-2 elsewhere, three seeds within 10%
    s = (0.95, 1, 1.05)
    m = [{"lnmed": 0.01 * v, "mse": 1e-4 * v} for v in s]
    fam = lambda q: {"x": [1e-7, 1e-3], "truth": [0.0, 0.0], "arms": {a: [{"lnmed": [v * q(t), 0.01 * v], "mse": [v * q(t) ** 2, 1e-4 * v], "pred": [q(t), 0]} for v in s]
                                                                      for a, t in arms.items()}}
    return {"bulk": {a: m for a in arms}, "core": {"arms": {a: m for a in arms}},
            "fams": {"coll_tg": {"all": fam(lambda t: t), "band": fam(lambda t: t)}, "soft_x": {"all": fam(lambda t: 0.01)}}}


def run(monkeypatch, capsys, top):
    old = coll({"final": 0.5, "factor_1668": 0.018, "factor_0353": 0.012})
    monkeypatch.setattr(k, "load", lambda f: {k.TTG: coll({"mantenna": top}) if "kit44" in f else old})
    k.main()
    return json.loads(capsys.readouterr().out.strip().split("\n")[-1])


def test_labels(monkeypatch, capsys):
    assert run(monkeypatch, capsys, 0.02)["label"] == "removing the fall suffices"
    assert run(monkeypatch, capsys, 0.057)["top"]["passes"] == {"factor_1668": False, "factor_0353": True}
    assert run(monkeypatch, capsys, 0.1)["label"] == "part of it"
    r = run(monkeypatch, capsys, 0.5)
    assert r["label"] == "the target is not the cause" and not r["worse_than_R"]
    assert k.label(True, True, ["lnmed.core"]) == "removing the fall cures the top at a cost elsewhere"
