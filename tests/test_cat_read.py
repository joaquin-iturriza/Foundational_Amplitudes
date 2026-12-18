"""analysis/loop_r/cat_read.py on two synthetic preds files: three U pools 3x better in arm B, U0 pools and trees the same.
    python tests/test_cat_read.py
"""
import os; os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.environ.setdefault("DATA_DIR", "/nonexistent")
import sys, json, os, numpy as np, tempfile
sys.path.insert(0, "analysis/loop_r"); import cat_read as C
d = tempfile.mkdtemp(); rng = np.random.default_rng(1)
names = ["t1", "t2", "u1", "u2", "u3", "z1", "z2", "z3"]
ready = {n: {"status": "U" if n[0] == "u" else "U0", "pools": {"p": {"vb_rel_spread": 0.3}}} for n in names if n[0] != "t"}
def mk(f, scale):
    pid = np.repeat(np.arange(8), 50); rt = rng.uniform(1, 2, 400)
    e = np.where(np.isin(pid, [2, 3, 4]), scale, 0.1) * rng.standard_normal(400)
    np.savez(f, names=np.array(names), process_id=pid, raw_truth=rt, raw_pred=rt * np.exp(e))
mk(d + "/a.npz", 0.1); mk(d + "/b.npz", 0.03); json.dump(ready, open(d + "/r.json", "w"))
C.main(["--a", d + "/a.npz", "--b", d + "/b.npz", "--ready", d + "/r.json", "--out", d + "/o.json"])
o = json.load(open(d + "/o.json")); assert o["primary"]["verdict"] == "Better", o["primary"]; assert o["groups"]["tree"] == 2
print("SELFTEST OK")
# a NaN prediction on one U pool is listed apart, not read as Level
z = dict(np.load(d + "/b.npz")); z["raw_pred"] = z["raw_pred"].copy(); z["raw_pred"][z["process_id"] == 2] = np.nan
np.savez(d + "/bn.npz", **z)
C.main(["--a", d + "/a.npz", "--b", d + "/bn.npz", "--ready", d + "/r.json", "--out", d + "/o2.json"])
o = json.load(open(d + "/o2.json")); assert o["not_finite"] == ["u1"] and o["primary"]["n"] == 2, o["primary"]
# a readiness record with a pool still lacking its sidecar refuses
ready["u3"]["status"] = "no_born"; json.dump(ready, open(d + "/r2.json", "w"))
try:
    C.main(["--a", d + "/a.npz", "--b", d + "/b.npz", "--ready", d + "/r2.json", "--out", d + "/o3.json"])
    raise SystemExit("an incomplete readiness record must refuse")
except AssertionError as e:
    assert "not complete" in str(e), e
print("NAN_AND_READY OK")
# --hists: arm B's |Delta| sits ~3x lower on the U pools; counts cover every event; the truth grid is the arms' common one
ready["u3"]["status"] = "U"; json.dump(ready, open(d + "/r.json", "w"))
C.main(["--a", d + "/a.npz", "--b", d + "/b.npz", "--ready", d + "/r.json", "--out", d + "/o4.json", "--hists", d + "/h.json"])
h = json.load(open(d + "/h.json")); P = h["pooled"]
assert h["pools"] == ["u1", "u2", "u3"] and P["n"] == 150 and sum(P["abs_a"]) == sum(P["abs_b"]) == 150, P["n"]
c = lambda k: np.array(P[k]) @ np.sqrt(np.array(P["abs_edges"][:-1]) * np.array(P["abs_edges"][1:])) / 150
assert 2 < c("abs_a") / c("abs_b") < 4.5, (c("abs_a"), c("abs_b"))
assert sum(P["tp"]["truth_a"]) == sum(P["tp"]["pred_a"]) == 150 and set(h["per_pool"]) == {"u1", "u2", "u3"}
assert all(len(h["per_pool"][n]["raw"][k]) == 50 for n in h["per_pool"] for k in ("truth_a", "pred_a", "truth_b", "pred_b"))
assert "raw" not in P   # the raw rows per pool only
print("HISTS OK")
# an exact-match row is counted apart, the run goes on; nothing clipped from the true-against-predicted grid
z = dict(np.load(d + "/b.npz")); z["raw_pred"] = z["raw_pred"].copy(); i = np.flatnonzero(z["process_id"] == 2)[0]
z["raw_pred"][i] = z["raw_truth"][i]; np.savez(d + "/bz.npz", **z)
C.main(["--a", d + "/a.npz", "--b", d + "/bz.npz", "--ready", d + "/r.json", "--out", d + "/o5.json", "--hists", d + "/h2.json"])
P = json.load(open(d + "/h2.json"))["pooled"]
assert P["n_zero_b"] == 1 and sum(P["abs_b"]) == 149 and sum(P["tp"]["pred_b"]) == sum(P["tp"]["truth_a"]) == 150, P["n_zero_b"]
print("HISTS_EDGE OK")
