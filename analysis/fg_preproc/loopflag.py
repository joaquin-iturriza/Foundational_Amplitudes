"""fg_preproc, loop-induced (Joaquin 2026-12-14, "why loop induced works so poorly"): does each run of the catalog_v4
F_g / F_R pair place a loop-induced process by its loop flag (the order feature L_QCD = 1) or by its particle content?

    python analysis/fg_preproc/loopflag.py recipes   recipes/loopflag/asis/<probe>.yaml; prints the flag-off reads'
                                                     ZS_ORDER_FEATURES (every probe's order features with L_QCD 0)
    python analysis/fg_preproc/loopflag.py fetch     a login read on Jean Zay of the four reads' npz -> data/loopflag.json
    python analysis/fg_preproc/loopflag.py analyse   per probe, arm and variant: med Delta, m; the flag's shift; figures
    python analysis/fg_preproc/loopflag.py selftest

Probes: held-out g g -> Z H at one loop on its two pools (v4_gg_zh_loop, catalog_v4's; hd_gg_zh_loop, MadEvent at 13 TeV,
read again after 6a06a45d1 gave it its order features [1, 0, 2, 2]), and the five trained loop-induced processes with
the same order vector [1, 0, 2, 2] (g g -> gamma gamma, Z gamma, Z Z, W+ W-, H H), all on their test split, 2000 events.
Each run reads every probe twice: as it is, and with the order features' L_QCD set to 0 (data.order_feature_override
through ZS_ORDER_FEATURES: the features only; the target, its order vector, the momenta and the particles unchanged). q (the run's predicted T, tools/zero_shot_parent.py) and t (the true T) per
event; the flag's shift is med(q_flagoff - q_asis) over the same events (pool rows checked equal).
"""
import json
import os
import subprocess
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA, FIGS = os.path.join(HERE, "data"), os.path.join(HERE, "figs")
REC = os.path.join(HERE, "recipes", "loopflag")
RUNS = {"g": "runs/fgpre_v4_targetFg_T16770_s42/sigma_stage", "R": "runs/fgpre_v4_targetR_T16770_s42/sigma_stage"}
SAVE = "zz_fg_loopflag_{arm}_{var}"          # under $SCRATCH (job_zero_shot_parent.sh ZS_SAVE)
TRAINED = ["v4_gg_aa_loop", "v4_gg_za_loop", "v4_gg_zz_loop", "v4_gg_wpwm_loop", "v4_gg_hh_loop"]
HELD = ["v4_gg_zh_loop", "hd_gg_zh_loop"]
SRC = {"v4_gg_zh_loop": "recipes/catalog_case_probes/H5_nob.yaml", "hd_gg_zh_loop": "recipes/catalog_case_probes/HD5_nob.yaml",
       **{n: "recipes/catalog_v4_train.yaml" for n in TRAINED}}
ORDER = [1, 0, 2, 2]
LABEL = {"v4_gg_aa_loop": r"$gg\to\gamma\gamma$", "v4_gg_za_loop": r"$gg\to Z\gamma$", "v4_gg_zz_loop": r"$gg\to ZZ$",
         "v4_gg_wpwm_loop": r"$gg\to W^+W^-$", "v4_gg_hh_loop": r"$gg\to HH$",
         "v4_gg_zh_loop": r"$gg\to ZH$ (held out)", "hd_gg_zh_loop": r"$gg\to ZH$, 13 TeV (held out)"}


def flag_off(o):
    return [0] + list(o[1:])


def recipes():
    d = os.path.join(REC, "asis")
    os.makedirs(d, exist_ok=True)
    for n, f in SRC.items():
        e = next(p for p in yaml.safe_load(open(os.path.join(ROOT, f)))["processes"] if p["name"] == n)
        yaml.safe_dump({"processes": [e]}, open(os.path.join(d, n + ".yaml"), "w"), sort_keys=False)
    print("PROBE_RECIPES=" + ",".join(os.path.relpath(os.path.join(d, n + ".yaml"), ROOT) for n in SRC))
    print("ZS_ORDER_FEATURES=" + json.dumps({n: flag_off(ORDER) for n in SRC}, separators=(",", ":")))


REMOTE = r'''
import json, os, sys
import numpy as np
save, names = json.loads(sys.argv[1]), json.loads(sys.argv[2])
out = {}
for key, d in save.items():
    for n in names:
        f = os.path.join(os.environ["SCRATCH"], d, n + ".npz")
        if not os.path.exists(f):
            out.setdefault(key, {})[n] = None
            continue
        with np.load(f) as z:
            r = {k: z[k].astype(np.float64).tolist() for k in ("t", "q")}
            r["rows"], r["pool"] = z["pool_row"].astype(np.int64).tolist(), str(z["pool"])
        a = np.load(r["pool"], mmap_mode="r")
        P = np.asarray(a[np.asarray(r["rows"])], np.float64)[:, :8].reshape(-1, 2, 4).sum(1)
        r["ln_shat"] = np.log(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1)).tolist()
        out.setdefault(key, {})[n] = r
print("LOOPFLAG " + json.dumps(out))
'''


def fetch():
    sys.path.insert(0, ROOT)
    from analysis.common.readers import site_python
    save = {f"{a}/{v}": SAVE.format(arm=a, var=v) for a in RUNS for v in ("asis", "flagoff")}
    r = site_python(REMOTE, [f"'{json.dumps(x)}'" for x in (save, list(SRC))], "LOOPFLAG", site="jeanzay", job=False,
                    timeout=60)   # a login read under a minute (D544): 28 npz of 2000 events and their pool rows
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"runs": RUNS, "commit": commit, "reads": r}, open(os.path.join(DATA, "loopflag.json"), "w"))
    print({k: sum(v is not None for v in x.values()) for k, x in r.items()})


def stats(D):
    """per probe and arm: m and med Delta (Delta = q - t) of each variant, the flag's shift med(q_flagoff - q_asis)"""
    out = {}
    for n in SRC:
        for a in RUNS:
            A, F = D[f"{a}/asis"].get(n), D[f"{a}/flagoff"].get(n)
            if A is None or F is None:
                continue
            # the same events and the same target: only the order features differ between the two reads
            assert A["rows"] and A["rows"] == F["rows"] and A["pool"] == F["pool"], (n, a)
            assert np.allclose(A["t"], F["t"]), (n, a, "the flag-off read changed the target")
            qa, qf, t = (np.array(x) for x in (A["q"], F["q"], A["t"]))
            out[(n, a)] = {"probe": n, "arm": a, "n": len(t), "med_t": float(np.median(t)),
                           "bias_asis": float(np.median(qa - t)), "m_asis": float(np.median(np.abs(qa - t))),
                           "bias_flagoff": float(np.median(qf - np.array(F["t"]))),
                           "m_flagoff": float(np.median(np.abs(qf - np.array(F["t"])))),
                           "shift": float(np.median(qf - qa)),
                           "shift_q16": float(np.quantile(qf - qa, .16)), "shift_q84": float(np.quantile(qf - qa, .84))}
    return out


def analyse():
    D = json.load(open(os.path.join(DATA, "loopflag.json")))["reads"]
    st = stats(D)
    for v in st.values():
        print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}))
    sys.path.insert(0, HERE)
    from fails import ARMS, draw
    # one panel per arm: per probe, the run's predicted level med q against the true level med t, as read (filled)
    # and with the loop flag off (open), y = x the truth
    recs, arms = [], {}
    for i, a in enumerate(RUNS):
        for n in SRC:
            v = st.get((n, a))
            if v is None:
                continue
            for var, op in (("asis", False), ("flagoff", True)):
                k = f"{n}/{var}"
                # colour names the process (its as-read arm in the legend), fill the variant (two grey keys)
                arms.setdefault(k, {"label": None if op else LABEL[n], "marker": "*" if n in HELD else "o",
                                    "color": f"C{list(SRC).index(n)}", "open": op, "line": "", "ms": 7 if n in HELD else 4})
                recs.append({"panel": i, "arm": k, "x": v["med_t"], "y": v["med_t"] + v["bias_" + var]})
    arms["key_asis"] = {"label": "order features as read", "marker": "o", "color": "black", "line": "", "key": True}
    arms["key_off"] = {"label": r"$L_{\rm QCD}=0$ in the order features", "marker": "o", "color": "black", "open": True,
                       "line": "", "key": True}
    arms["diag"] = {"label": r"$\mathrm{med}\,T_{\rm pred}=\mathrm{med}\,T_{\rm true}$", "marker": None, "color": "grey",
                    "line": ":"}
    for i in range(len(RUNS)):   # y = x over each panel's true range: a point on it predicts the level exactly
        xs = [d["x"] for d in recs if d["panel"] == i]
        recs += [{"panel": i, "arm": "diag", "x": x, "y": x} for x in (min(xs), max(xs))]
    draw({"kind": "panels", "out": os.path.join(FIGS, "loopflag_levels"), "arms": arms, "records": recs,
          "panels": [{"label": ARMS["g"]["label"]}, {"label": ARMS["R"]["label"]}], "sharey": False,
          "xlabel": r"$\mathrm{med}\,T_{\rm true}$", "ylabel": r"$\mathrm{med}\,T_{\rm pred}$", "legend_each": False,
          "legend_spare": True, "ncols": 3})
    return st


def selftest():
    assert flag_off([1, 0, 2, 2]) == [0, 0, 2, 2]
    D = {f"{a}/{v}": {"p": {"t": [0.0, 1.0, 2.0], "q": [x + (3.0 if v == "flagoff" else 1.0) for x in (0.0, 1.0, 2.0)],
                            "rows": [1, 2, 3], "pool": "x"}} for a in RUNS for v in ("asis", "flagoff")}
    global SRC
    keep, SRC = SRC, {"p": None}
    try:
        s = stats(D)[("p", "g")]
    finally:
        SRC = keep
    assert s["shift"] == 2.0 and s["bias_asis"] == 1.0 and s["m_flagoff"] == 3.0, s
    print("selftest ok")


if __name__ == "__main__":
    {"recipes": recipes, "fetch": fetch, "analyse": analyse, "selftest": selftest}[sys.argv[1]]()
