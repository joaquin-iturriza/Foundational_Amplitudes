"""loop_transfer_uudd step 1: V/B per event and MadLoop's cost per point on the one-loop pools of the transfer study.

Reads, on CC (a CPU job through site_python), the npz files scripts/job_vob_born.sh wrote (born_of_pool: per row the
Born B, c0, the mass-scheme shift, the recomputed and the stored V) and its per-pool BORN_OF_POOL lines (seconds per
event), the VOB_PROBE entry of the same job (e+e- -> Z Z electroweak: its generated rows, Born sidecar and logs), and the squared-order lists of the u u~ -> d d~ MadLoop standalone. Per pool: rows, the share of V < 0,
std ln|V/B| with the stored V and with the shift taken out (c0 alone), median V/B, seconds per MadLoop point. Every V/B
here is the coupling-stripped coefficient c of V = c (a/2pi) B the pools store (a = alpha_s for a QCD loop, alpha for an
electroweak one, fixed couplings): a QCD and an EW c are coefficients of different couplings. The figure's shape() is c
with the shift out (c0 on a QCD pool; an EW pool has no shift, c = V/B).

    python3 analysis/loop_transfer_uudd/vb_cost.py <vob job dir> [--cached]
        -> analysis/loop_transfer_uudd/data/vb_cost.json; the last line printed is that JSON.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from analysis.common.readers import site_python  # noqa: E402

CACHE = os.path.join(HERE, "data", "vb_cost.json")

REMOTE = r'''
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.getcwd())
import mg5_pipeline_final as mg
vob = sys.argv[1]
def stats(v, b, c0=None):
    r = v / b
    d = {"n": int(v.size), "frac_V_neg": float((v < 0).mean()), "std_ln_VB": float(np.log(np.abs(r)).std()),
         "median_VB": float(np.median(r)), "p10_VB": float(np.quantile(r, .1)), "p90_VB": float(np.quantile(r, .9))}
    if c0 is not None and np.isfinite(c0).all():   # an electroweak pool has no c0 (nan): its V/B is the shape
        d["frac_c0_neg"] = float((c0 < 0).mean())
        d["std_ln_c0"] = float(np.log(np.abs(c0)).std())
    return d
import datagen
EDGES = np.linspace(-8, 8, 161)
def shape(name, r, rows):
    """for the figure: r = c, the coupling-stripped coefficient with the shift out; ln|c| - its median in EDGES, and
    the median ln|c| in 10 log bins of sqrt(s)"""
    lr = np.log(np.abs(r)); m = np.median(lr)
    q = rows[:, 0:4] + rows[:, 4:8]
    sq = np.sqrt(np.maximum(q[:, 0] ** 2 - (q[:, 1:] ** 2).sum(1), 0))
    be = np.geomspace(sq.min(), sq.max() * (1 + 1e-9), 11); k = np.digitize(sq, be) - 1
    return {"hist": np.histogram(np.clip(lr - m, EDGES[0] + 1e-9, EDGES[-1] - 1e-9), EDGES)[0].tolist(),   # beyond: in the edge bins
            "n_beyond": int((np.abs(lr - m) > EDGES[-1]).sum()), "median_ln": float(m), "sqrts_edges": be.tolist(),
            "sqrts_median_ln": [float(np.median(lr[k == j])) if (k == j).any() else None for j in range(10)]}
out = {"pools": {}, "sec_per_event": {}, "edges": EDGES.tolist(), "shape": {}}
for f in sorted(glob.glob(os.path.join(vob, "*.npz"))):
    z = np.load(f); name = os.path.basename(f)[:-4]
    out["pools"][name] = stats(z["stored"], z["born"], z["c0"]) | {
        "median_shift": float(np.median(z["shift"])), "n_rel_above_1e-6": int(
            (np.abs(z["value"] - z["stored"]) > 1e-6 * np.abs(z["stored"])).sum())}
    if name.endswith("_train"):
        rows = np.load(os.path.join(datagen.train_cache_dir(), name + "_amplitudes.npy"), mmap_mode="r")[z["idx"]]
        c0 = z["c0"]
        out["shape"][name] = shape(name, c0 if np.isfinite(c0).all() else z["stored"] / z["born"], rows)
for f in sorted(glob.glob(os.path.join(vob, "*.log"))):
    for l in open(f):
        if l.startswith("BORN_OF_POOL "):
            s = json.loads(l.split(" ", 1)[1])
            out["sec_per_event"][s["pool"]] = s.get("sec_per_event")
for p in sorted(glob.glob(os.path.join(vob, "probe", "*_probe.npy"))):   # VOB_PROBE: an entry with no pool
    a = np.load(p); b = np.load(p[:-4] + ".born.npy")
    out["pools"][os.path.basename(p)[:-4]] = stats(a[:, -1], b)
    out["shape"][os.path.basename(p)[:-4]] = shape(p, a[:, -1] / b, a)
for f in sorted(glob.glob(os.path.join(vob, "probe_*_gen.log")) + glob.glob(os.path.join(vob, "build_*.log"))):
    for l in open(f):
        m = re.search(r"MadLoop s/event=(\S+)", l)
        if m: out["sec_per_event"][os.path.basename(f)[:-4]] = float(m.group(1))
        if "[CERTIFY]" in l: out.setdefault("certify", []).append(os.path.basename(f) + ": " + l.strip())
sa = glob.glob(os.path.join(mg.WORK_DIR, "uubar_ddbar_virt_standalone", "SubProcesses", "P0_*"))
if sa:
    lines = []
    for fn in ("loop_matrix.f", "born_matrix.f", "matrix.f"):
        q = os.path.join(sa[0], fn)
        if os.path.exists(q):
            lines += [fn + ": " + l.strip() for l in open(q) if re.search(r"SPLITORDER|SQSO|ORDERNAMES", l, re.I)
                      and ("DATA" in l or "PARAMETER" in l)]
    out["uubar_ddbar_split_orders"] = lines[:40]
print("VB_COST " + json.dumps(out))
'''


def main():
    if "--cached" in sys.argv and os.path.exists(CACHE):
        st = json.load(open(CACHE))
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        st = site_python(REMOTE, args, "VB_COST", site="ccin2p3")
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        json.dump(st, open(CACHE, "w"), indent=1)
    for k, v in st["pools"].items():
        print("%-42s n %6d  V<0 %.3f  std ln|c| (c=V/(B a/2pi), stored) %.4g  std ln|c0| (shift out) %s  median c %.4g" % (
            k, v["n"], v["frac_V_neg"], v["std_ln_VB"], "%.4g" % v["std_ln_c0"] if "std_ln_c0" in v else "-",
            v["median_VB"]))
    for k, v in st["sec_per_event"].items():
        print("%-42s %s s per MadLoop point" % (k, v))
    for l in st.get("uubar_ddbar_split_orders", []):
        print(l)
    print(json.dumps(st))


if __name__ == "__main__":
    main()
