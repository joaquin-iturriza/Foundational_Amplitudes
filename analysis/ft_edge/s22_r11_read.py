"""ft_edge step 22 revision 11 (step22_design.txt, "Revision 11" and its correction): the fidelity reads F1' and F3'.
F1' (runs/ftedge_s22_valcheck_r3, job_valcheck.sh with 10 repeats and --hash-frames): per run agree_r11 (the record as
one more draw of the 10 repeats, trajectory.pred_ok); the confirmation (FIX B) per run, only on runs whose 10 free
repeats spread by more than tol_F1b: their 3 hashed repeats must spread by <= tol_F1b; per arm rel_sd and the frame
vectors the regularizers change per validation (FIX A, described). F3' (runs/ftedge_s22_check_r11, job_check.sh outs
with 10 repeats): per continuation and kept step (0 excluded) agree_r11. F3 kept for the check's probe reads (f3_probe).
    python3 analysis/ft_edge/s22_r11_read.py [--fetch]   -> data/s22_r11_read.json
"""
import json, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def fetch():
    out = {}
    for name, d in (("f1", "runs/ftedge_s22_valcheck_r3"), ("f3", "runs/ftedge_s22_check_r11")):
        r = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--",
                            f"cd {d} && for f in *.json; do [ $f = maxz.json ] && continue; echo; echo \"FTR11 $f\"; cat $f; done"],
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-500:]
        out[name] = {b.split("\n", 1)[0]: json.loads(b.split("\n", 1)[1].strip()) for b in r.stdout.split("\nFTR11 ")[1:]}
    json.dump(out, open(os.path.join(DATA, "s22_r11_raw.json"), "w"), indent=1)
    print(f"F1' {len(out['f1'])} rows, F3' {len(out['f3'])} continuations")


def arm_of(rd):
    m = re.search(r"ftedge_s(2[12]|17)_(?:cont_)?([A-Za-z]+)_ee", rd)
    return f"s{m.group(1)}_{m.group(2)}"


def f3_probe():
    """revision 11 keeps F3 for the check's probe reads: each continuation's probe med_r0 at 24388, 28660, 33000 against
    its stored trajectory med_r at k, within 4 x 2^-24 x 2^floor(log2 max|z_k|) x sigma (max|z| from
    data/valcheck_r2/maxz.json, the outputs-only npz of the same continuation; sigma its prepd_std)"""
    c = json.load(open(os.path.join(DATA, "step22c_check.json")))
    mz = json.load(open(os.path.join(DATA, "valcheck_r2", "maxz.json")))
    rows = []
    for rd, p in sorted(c["probe"].items()):
        a, t = rd.split("runs/")[-1].split("/")[:2]
        m, sig = mz[f"runs/ftedge_s22_check/{a}_{t}_outs.json.npz"], c["outputs"][rd]["prepd_std"]
        for x in p["reads"]:
            k, ref = x["step"], c["traj"][rd].get(str(x["step"]))
            tol = float(4 * 2.0 ** -24 * 2.0 ** np.floor(np.log2(m[f"z_{k}"])) * sig)
            rows.append({"run": rd, "arm": arm_of(rd), "k": k, "over_tol": None if ref is None else abs(x["med_r0"] - ref) / tol,
                         "agree": ref is not None and abs(x["med_r0"] - ref) <= tol})
    return rows


def read(raw):
    f1, conf, arms = [], [], {}
    for n, r in sorted(raw["f1"].items()):
        reps = np.asarray(r["val_mse_repeats"])
        free = float((reps.max() - reps.min()) / r["tol"])
        row = {"run": n, "arm": arm_of(r["run_dir"]), "agree_r11": r["agree_r11"], "miss_sd": r["miss_sd_r11"],
               "rel_sd": r["rel_sd"], "free_spread_over_tol": free, "hashed_spread_over_tol": r["hashed_spread_over_tol"],
               "frame_reg_per_val": r["frame_reg_per_val"], "agree_r10": r["agree"]}
        f1.append(row)
        if free > 1:   # FIX B: only a run whose free repeats spread beyond tol tests the cause
            conf.append({"run": n, "free": free, "hashed": r["hashed_spread_over_tol"],
                         "pass": r["hashed_spread_over_tol"] is not None and r["hashed_spread_over_tol"] <= 1})
        a = arms.setdefault(row["arm"], {"rel_sd": [], "frame_reg": []})
        a["rel_sd"].append(r["rel_sd"])
        a["frame_reg"].append(sum(r["frame_reg_per_val"].values()) if r["frame_reg_per_val"] else None)
    f3 = []
    for n, o in sorted(raw["f3"].items()):
        for s in o["steps"]:
            if s["step"] and "agree_r11" in s:
                f3.append({"run": n, "arm": arm_of(o["run_dir"]), "step": s["step"], "agree_r11": s["agree_r11"],
                           "miss_sd": s["miss_sd_r11"]})
    f3p = f3_probe()
    return {"f3_probe": f3p, "f3_probe_failed": [r for r in f3p if not r["agree"]], "f1": f1, "f1_failed": [r["run"] for r in f1 if not r["agree_r11"]],
            "confirmation": conf, "cause_confirmed": bool(conf) and all(c["pass"] for c in conf),
            "f3_reads": len(f3), "f3_failed": [r for r in f3 if not r["agree_r11"]],
            "per_arm": {a: {"rel_sd_median": float(np.median(v["rel_sd"])), "rel_sd_max": float(max(v["rel_sd"])),
                            "frame_reg_per_val": v["frame_reg"]} for a, v in sorted(arms.items())}}


def main():
    if "--fetch" in sys.argv:
        fetch()
    res = read(json.load(open(os.path.join(DATA, "s22_r11_raw.json"))))
    json.dump(res, open(os.path.join(DATA, "s22_r11_read.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("f1_failed", "cause_confirmed", "f3_reads")}), f"F3 probe {len(res['f3_probe'])} reads, failed {len(res['f3_probe_failed'])}, max {max(r['over_tol'] or 0 for r in res['f3_probe']):.3g}",
          f"F3' failed {len(res['f3_failed'])}", json.dumps(res["confirmation"]), json.dumps(res["per_arm"]), sep="\n")


if __name__ == "__main__":
    main()
