"""kit44_read: the design's four outcomes on made-up collections, the band read, a worse benchmark score, a blown-up seed left out."""
import json, os, sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis", "kit_benchmark"))
import kit44_read as k  # noqa: E402

S = (0.95, 1, 1.05)


def coll(arms, band=None):   # {arm: error along the top, or one per seed}; 1e-2 elsewhere, three seeds within 10%
    per = lambda t: t if isinstance(t, tuple) else tuple(v * t for v in S)
    m = [{"lnmed": 0.01 * v, "mse": 1e-4 * v} for v in S]
    fam = lambda q: {"x": [1e-7, 1e-3], "truth": [0.0, 0.0], "arms": {
        a: [{"lnmed": [e, 0.01 * v], "mse": [e ** 2, 1e-4 * v], "pred": [e, 0]} for v, e in zip(S, per(q(a)))] for a in arms}}
    return {"bulk": {a: m for a in arms}, "core": {"arms": {a: m for a in arms}},
            "fams": {"coll_tg": {"all": fam(arms.get), "band": fam((band or arms).get)}, "soft_x": {"all": fam(lambda a: 0.01)}}}


def run(monkeypatch, capsys, top, band=None, p99=0.1, argv=()):
    old = coll({"final": 0.5, "factor_1668": 0.018, "factor_0353": 0.012})
    new = coll({"mantenna": top}, band and {"mantenna": band})
    res = lambda tag, q: {f"kit_A_{k.TTG}_n100000_t1831_{tag}_seeds_seed{s}": {
        "slopes": {"soft_x/me2": {"pred": 1 + 0.01 * v, "truth": 1}},
        "strata": {"hard_test/soft_x_1e-07_1e-06": {"bias": 0.1 * v, "p99_abs": q * v, "me2_weighted_rel_err": 0.1 * v}}} for s, v in zip((42, 43, 44), S)}
    R = {"41": {"runs": {n: r for a in ("final", *k.TOP) for n, r in res(k.ARMS[a], 0.1).items()}}, "44": {"runs": res(k.ARMS["mantenna"], p99)}}
    monkeypatch.setattr(k, "load", lambda f: R[f[-7:-5]] if "result" in f else {k.TTG: new if "kit44" in f else old})
    k.main(list(argv))
    return json.loads(capsys.readouterr().out.strip().split("\n")[-1])


def test_labels(monkeypatch, capsys):
    assert run(monkeypatch, capsys, 0.02)["label"] == "removing the fall suffices"
    assert run(monkeypatch, capsys, 0.057)["top"]["passes"] == {"all.factor_1668": False, "all.factor_0353": True, "band.factor_1668": False, "band.factor_0353": True}
    assert run(monkeypatch, capsys, 0.1)["label"] == "part of it"
    r = run(monkeypatch, capsys, 0.5)
    assert r["label"] == "the target is not the cause" and not r["worse_than_R"]


def test_band_and_scores(monkeypatch, capsys):
    assert run(monkeypatch, capsys, 0.02, band=0.3)["label"] == "part of it"
    r = run(monkeypatch, capsys, 0.02, p99=0.2)
    assert r["label"] == "removing the fall cures the top at a cost elsewhere" and r["worse_than_R"] == ["score.p99_abs.soft_x_1e-07_1e-06"]


def test_blown_up_seed(monkeypatch, capsys):
    r = run(monkeypatch, capsys, (0.02, 0.1, 5.0), argv=("--without", "mantenna:44"))
    assert r["label"] == "the target is not the cause" and r["without"]["label"] == "part of it"   # the bad seed widens the bar
    assert r["without"]["lnmed.mantenna.coll_tg"]["n"] == 2 and r["without"]["dropped"] == ["mantenna:44"]
    r = run(monkeypatch, capsys, 0.02, argv=("--without", "final:43"))
    assert r["without"]["lnmed.final.coll_tg"]["n"] == 2
    with pytest.raises(AssertionError):
        run(monkeypatch, capsys, 0.02, argv=("--without", "mantena:44"))
