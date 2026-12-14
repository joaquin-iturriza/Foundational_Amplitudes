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
