"""Why does K track V/B on KIT and not on our pools? (Joaquin 2026-12-06, D854: "Still, there is clearly something lt
working with the K factor, you need to investigate kt and iterate to get something that works")
Truth only, no model. collect: one CC CPU job sends home, per pool, NMAX test rows (momenta, PDG ids, signed V/B = stored
target over its Born sidecar, as experiment.py init_data) and each pool's generation metadata (the sidecar identity and
any pool .json), so every term of U is recomputed here with this checkout's loop_factor.py.
    python analysis/loop_r/kterms.py collect   # CC CPU job (call again to read): data/kterms.json
    python analysis/loop_r/kterms.py read      # term-by-term fits: data/kterms_read.json
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "data", "kterms.json")
# pool name stems on CC's DATA_DIR (test split; KIT's test file holds 200000 rows, the first NMAX are read)
POOLS = ["kit_ee_tt__virt_finite_346-50000GeV_test_n200000_kit", "gg_ttbar_nlo_345-1000GeV_test",
         "uubar_ddbar_qcdborn_nlo_25-1000GeV_test", "uubar_ZZ_nlo_192-1000GeV_test", "uubar_Zg_nlo_96-1000GeV_test",
         "v4_epem_ccxg_nlo_30-6000GeV_test"]
NMAX = 5000
REMOTE = r'''
import glob, json, os, sys
import numpy as np
import siteconf
NMAX = int(sys.argv[1]); out = {}
for stem in sys.argv[2:]:
    hits = sorted(glob.glob(os.path.join(siteconf.DATA_DIR, stem + "*amplitudes.npy")), key=len)
    if not hits:
        out[stem] = {"missing": True}; continue
    f = hits[0]
    a = np.asarray(np.load(f, mmap_mode="r")[:NMAX], np.float64)
    b = np.asarray(np.load(f[:-4] + ".born.npy", mmap_mode="r")[:NMAX], np.float64).reshape(-1)
    n = (a.shape[1] - 1) // 5
    meta = {}
    for m in (f[:-4] + ".born.npy.json", f[:-4] + ".json", f + ".json"):
        if os.path.exists(m):
            meta[os.path.basename(m)] = json.load(open(m))
    out[stem] = {"file": f, "n": n, "p4": np.round(a[:, :4 * n], 9).tolist(), "pdg": a[0, 4 * n:5 * n].astype(int).tolist(),
                 "v": a[:, -1].tolist(), "born": b.tolist(), "meta": meta}
print("KTERMS " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    res = site_python(REMOTE, [str(NMAX), *POOLS], "KTERMS", site="ccin2p3", job=True, timeout=3000)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"src": "analysis/loop_r/kterms.py collect", "pools": res}, open(OUT, "w"))
    print(f"wrote {OUT}: " + ", ".join(f"{k} {'missing' if v.get('missing') else len(v['v'])}" for k, v in res.items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect"])
    a = ap.parse_args()
    {"collect": collect}[a.what]()
