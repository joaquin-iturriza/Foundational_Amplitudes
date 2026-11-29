"""Trace the pools tools/unshift_pools.py left uncorrected or unchecked (plan ladder_data_check): per manifest record
whose status is not 'corrected', what differs between MadLoop's re-evaluation and the stored column, from the npz
files the run kept in $SCRATCH/zz_unshift, plus a direct MadLoop call on a few rows for the return code and the double
pole. Prints UNSHIFT_TRACE <json>. CPU job on the site (scripts/job_unshift_pools.sh UNSHIFT_MODE=trace)."""
import glob, json, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import nlo_madloop as ML
import nlo_pole_check as PC
import nlo_virtual_pipeline as NV

WORK = os.path.join(os.environ["SCRATCH"], "zz_unshift")
N_DIRECT = 5


def q(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.0, 0.1, 0.5, 0.9, 1.0])] if x.size else None


def direct(rec, inv, rows):
    """MadLoop's raw return on `rows` of the pool: rc, born, c0, c2 against the predicted double pole."""
    seen = []
    orig = ML.evaluate
    ML.evaluate = lambda *a, **k: seen.append(orig(*a, **k)) or seen[-1]
    e = inv[rec["pool"]]
    ev, balanced, last, info = NV.virt_evaluator(e["virt_base"], True, e["alphas_mz"], e["prefactor"], True)
    cfg = NV.VIRT_PROCESSES[e["virt_base"]]
    npart = len(cfg["pdg_ids"])
    d = np.load(rec["pool"] + (".shifted" if os.path.exists(rec["pool"] + ".shifted") else ""), mmap_mode="r")
    bm = NV.beam_masses(cfg)
    c2_pred = PC.double_pole(cfg["pdg_ids"], [bm.get(abs(int(p)), 0.0) for p in cfg["pdg_ids"][:2]]
                             + list(cfg["m_finals"]))
    out = []
    for i in rows:
        row = np.asarray(d[int(i)], float)
        mom = row[:npart * 4].reshape(npart, 4)
        p = mom[0] + mom[1]
        sq = float(np.sqrt(p[0] ** 2 - (p[1:] ** 2).sum()))
        seen.clear()
        val, ok = ev(balanced(mom), sq)
        r = seen[-1] if seen else {}
        out.append({"row": int(i), "sqrts": sq, "ok": bool(ok), "rc": int(r.get("rc", -1)), "born": r.get("born"),
                    "c0": r.get("c0"), "c2": r.get("c2"), "c2_pred": float(c2_pred), "value": float(val),
                    "stored": float(row[-1])})
    ML.evaluate = orig
    return out


def trace(rec, inv):
    tag = os.path.join(WORK, os.path.basename(rec["pool"])[:-len(".npy")])
    t = {k: rec.get(k) for k in ("status", "process", "pool", "m", "reproduce", "check")}
    npz = tag + (".check.npz" if rec["status"] == "check_failed" else ".full.npz")
    if not os.path.exists(npz):
        t["npz"] = f"missing {npz}"
        return t
    z = np.load(npz)
    ok = z["rc_ok"]
    rel = np.abs(z["value"] - z["stored"]) / np.maximum(np.abs(z["stored"]), 1e-300)
    t["n_ok"], t["n"] = int(ok.sum()), int(ok.size)
    if rec["status"] == "check_failed":
        # the check compares to the corrected column; scale the same difference by the shifted original instead
        f = rec["pool"] + ".shifted"   # gone once revert-failed put the stored original back at the pool's path
        sh = np.load(f if os.path.exists(f) else rec["pool"], mmap_mode="r")[z["idx"], -1]
        relsh = np.abs(z["value"] - z["stored"]) / np.abs(sh)
        bad = np.where(ok & (rel > 1e-6))[0]
        t["bad_rows"] = [{"row": int(z["idx"][j]), "rel_corrected": float(rel[j]), "rel_to_shifted": float(relsh[j]),
                          "corrected_over_shifted": float(z["stored"][j] / sh[j])} for j in bad]
        t["max_rel_to_shifted"] = float(relsh[ok].max())
        return t
    if ok.any():
        t["rel_q"] = q(rel[ok])
        t["n_rel_above"] = {e: int((rel[ok] > 10.0 ** -e).sum()) for e in (5, 6, 7, 8)}
        r = z["stored"][ok] / z["value"][ok]
        t["stored_over_value_q"] = q(r)
        # residual in Born units: (stored - value)/born, which a different shift mass or rule shows as a ln s trend
        res = (z["stored"][ok] - z["value"][ok]) / z["born"][ok]
        t["residual_over_born_q"] = q(res)
        d = np.load(rec["pool"], mmap_mode="r")[z["idx"][ok]]
        p = d[:, :8].reshape(-1, 2, 4).sum(1)
        s = p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1)
        if res.size > 10:
            A = np.c_[np.ones_like(s), np.log(s)]
            coef, *_ = np.linalg.lstsq(A, res, rcond=None)
            t["residual_fit_a_plus_b_ln_s"] = [float(c) for c in coef]
            t["residual_fit_rms"] = float(np.sqrt(np.mean((A @ coef - res) ** 2)))
            t["residual_corr_ln_s"] = float(np.corrcoef(np.log(s), res)[0, 1])
            t["shift_over_born_q"] = q(z["shift"][ok])
            t["c0_q"] = q(z["c0"][ok])
        worst = np.where(ok)[0][np.argsort(-rel[ok])[:N_DIRECT]]
    else:
        worst = np.arange(min(N_DIRECT, ok.size))
    t["worst"] = [{"row": int(z["idx"][j]), "rel": float(rel[j]), "c0": float(z["c0"][j]), "born": float(z["born"][j]),
                   "shift": float(z["shift"][j]), "value": float(z["value"][j]), "stored": float(z["stored"][j])}
                  for j in worst]
    t["direct"] = direct(rec, inv, [z["idx"][j] for j in worst[:N_DIRECT]])
    return t


def main():
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(WORK, "manifest_*.jsonl"))) for l in open(f)
            if l.startswith("{")]
    bad = [r for r in recs if r.get("status") != "corrected"]
    if len(sys.argv) > 1:      # one pool per process: matrix2py imports once, so a second MadLoop module would not load
        inv = {e["pool"]: e for e in json.load(open(os.path.join(WORK, "inventory.json")))["pools"]}
        print("TRACE_ONE " + json.dumps(trace(bad[int(sys.argv[1])], inv)), flush=True)
        return
    import subprocess
    out = []
    for i, r in enumerate(bad):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), str(i)], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("TRACE_ONE ")]
        # one pool's failure never hides the others' traces
        out.append(json.loads(line[-1][len("TRACE_ONE "):]) if line else
                   {"pool": r.get("pool"), "status": r.get("status"), "trace_error": (p.stderr or p.stdout)[-500:]})
    print("UNSHIFT_TRACE " + json.dumps({"n_records": len(recs), "traced": out}), flush=True)


if __name__ == "__main__":
    main()
