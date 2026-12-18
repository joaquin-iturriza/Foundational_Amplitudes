"""The read of loop_r's matched tests (plan loop_r steps 2 and 3; step 12's threshold contrast on step 2's V/B arm):
per process, arm, D_train = 10^(k/2) and seed, median |ln(|V_pred|/|V_true|)| over the 5000 test events (bulk) and in 12
equal-count bins of each process's region variable, MSE(ln|V|) beside it. V_true is the pool's stored V on the
event's pool row and V_pred the run's raw V/B prediction times the pool's exact Born (analysis/loop_transfer_uudd/
transfer_read.py collect), never eval_delta's raw_truth, which is the sign head's abslog floor on ~1% of the events.

    python analysis/loop_r/matched.py collect --step 2|3   # Jean Zay CPU job (call again to read): data/matched.npz
    python analysis/loop_r/matched.py read --step 2|3      # data/matched_step<N>.json (and step 12's contrast)
    python analysis/loop_r/matched.py plot --step 2|3      # figs/m<N>_*.png/.pdf through tools/plot.py specs

Comparison of arm A against arm B in one region (designs of 2026-12-05 04:35 and 01:39): r_D = ln(m_A,D / m_B,D), m =
the 3-seed median; s_D = the larger of the two arms' seed spreads ln(max/min); A better when mean_D r_D < -mean_D s_D,
worse when > +mean_D s_D, else level.
"""
import argparse, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault("LTR_FAM", "ltumk_loopr_")   # transfer_read's npz suffix: data/transfer_read_loopr.npz
sys.path.insert(0, os.path.join(ROOT, "analysis", "loop_transfer_uudd"))
import transfer_read as T  # noqa: E402

KS = (4, 5, 6, 7, 8)
SEEDS = (42, 43, 44)
STEPS = {"2": {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), "arms": ("vb", "vbk"),
               "pairs": (("vbk", "vb"),)},
         "3": {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbk", "vbks"),
               "pairs": (("vbk", "vb"), ("vbks", "vb"), ("vbks", "vbk"))},
         "2d": {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), "arms": ("vb", "vbk"),
                "pairs": (("vbk", "vb"),)},   # step 12: D_train 10^4 only, float64
         "5": {"procs": ("uubar_ddbar_qcdborn_nlo",), "arms": ("vb", "vbthr"), "pairs": (("vbthr", "vb"),)},
         # step 13, step 5's NO branch: the threshold arm at its own lr-search bests against the V/B arm at the V/B
         # search's bests (step 5's TF32-off lr_m5_vb runs): best against best
         "13": {"procs": ("uubar_ddbar_qcdborn_nlo",), "arms": ("vb", "vbthr"), "pairs": (("vbthr", "vb"),),
                "arm_step": {"vb": "5"}},
         # step 15 (K_L, data.target_loop_line) against V/B at the V/B bests, d4-d8; the V/B controls carry the names of
         # the steps that trained them (arm_step may be a function of process, D and seed)
         "15": {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), "arms": ("vb", "vbkl"),
                "pairs": (("vbkl", "vb"),),
                "arm_step": {"vb": lambda p, k, s: "5" if p.startswith("uubar_dd") else "2t" if k <= 6 else "15c"}},
         "15s": {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbkl"), "pairs": (("vbkl", "vb"),),
                 "arm_step": {"vb": lambda p, k, s: "3t" if s == 42 and k <= 6 else "15s"}}}
# step 16 (subtraction target): T = V/B - U and V/B - (c + sum_k a_k U_k) against step 15's V/B controls, d4-d8
STEPS["16"] = {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"), "arms": ("vb", "vbsu", "vbsl"),
               "pairs": (("vbsu", "vb"), ("vbsl", "vb")), "arm_step": STEPS["15"]["arm_step"]}
STEPS["16s"] = {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbsu", "vbsl"),
                "pairs": (("vbsu", "vb"), ("vbsl", "vb")), "arm_step": STEPS["15s"]["arm_step"]}
# step 17: K_L at its own lr-search bests (3 seeds, d4-d6, D839) against step 15's V/B controls
STEPS["17"] = {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo"), "arms": ("vb", "vbklo"),
               "pairs": (("vbklo", "vb"),), "ks": (4, 5, 6), "arm_step": STEPS["15"]["arm_step"]}
STEPS["17s"] = {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbklo"),
                "pairs": (("vbklo", "vb"),), "ks": (4, 5, 6), "arm_step": STEPS["15s"]["arm_step"]}
# step 20: the subtraction arms at their own lr-search bests (3 seeds, d4-d6, D839) against step 15's V/B controls
STEPS["20"] = {"procs": ("uubar_ZZ_nlo",), "arms": ("vb", "vbsuo", "vbslo"), "pairs": (("vbsuo", "vb"), ("vbslo", "vb")),
               "ks": (4, 5, 6), "arm_step": {**STEPS["15"]["arm_step"], "vbsuo": "20u", "vbslo": "20l"}}
STEPS["20s"] = {"procs": ("uubar_Zg_nlo",), "arms": ("vb", "vbslo"), "pairs": (("vbslo", "vb"),), "ks": (4, 5, 6),
                "arm_step": {**STEPS["15s"]["arm_step"], "vbslo": "20s"}}
# step 21: V/B - U on g g -> t t~ at the V/B bests against step 15's V/B controls, d4-d8
# step 22 (plan loop_r step 16): V/B - U_full (U plus the I-operator's single logs) against step 16's V/B - U, and V/B
# (Z Z not run: U_sl = 0 there, V/B - U_full is step 16's V/B - U by construction)
STEPS["22"] = {"procs": ("uubar_ddbar_qcdborn_nlo",), "arms": ("vb", "vbsu", "vbsuf"),
               "pairs": (("vbsuf", "vbsu"), ("vbsuf", "vb")), "arm_step": {**STEPS["15"]["arm_step"], "vbsu": "16"}}
STEPS["22s"] = {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbsu", "vbsuf"),
                "pairs": (("vbsuf", "vbsu"), ("vbsuf", "vb")), "arm_step": {**STEPS["15s"]["arm_step"], "vbsu": "16s"}}
# step 23 (plan loop_r step 17): V/B - U on g g -> t t~ at its own lr-search bests against V/B at the V/B bests, d4-d6
STEPS["23"] = {"procs": ("gg_ttbar_nlo",), "arms": ("vb", "vbsuo"), "pairs": (("vbsuo", "vb"),), "ks": (4, 5, 6),
               "arm_step": {**STEPS["15"]["arm_step"], "vbsuo": "23"}}
STEPS["21"] = {"procs": ("gg_ttbar_nlo",), "arms": ("vb", "vbsu"), "pairs": (("vbsu", "vb"),),
               "arm_step": {**STEPS["15"]["arm_step"], "vbsu": "21"}}
# step 16 on Z Z at 8 seeds (42-44 as step 16, 45-49 from step 16z, arm and V/B control both)
STEPS["16zz"] = {"procs": ("uubar_ZZ_nlo",), "arms": ("vb", "vbsu", "vbsl"), "pairs": (("vbsu", "vb"), ("vbsl", "vb")),
                 "seeds": (42, 43, 44, 45, 46, 47, 48, 49),
                 "arm_step": {"vb": lambda p, k, s: "16z" if s >= 45 else STEPS["15"]["arm_step"]["vb"](p, k, s),
                              "vbsu": lambda p, k, s: "16z" if s >= 45 else "16",
                              "vbsl": lambda p, k, s: "16z" if s >= 45 else "16"}}
# step 24 (the question to Joaquin of 2026-12-14): V/B, (V/B)/K and V/B - U side by side at the V/B search bests, d4-d8,
# seeds 42-44, on the five pools: K arms from steps 2 (2->2) and 3 (q q~ g), V/B - U from steps 16, 16s and 21, the V/B
# controls those two read (steps 15/15s'). The K arms trained with TF32 matmuls on (before D829), the other two off.
_TWO = ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo")
STEPS["24"] = {"procs": _TWO + ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbk", "vbsu"),
               "pairs": (("vbsu", "vb"), ("vbk", "vb"), ("vbsu", "vbk")),
               "arm_step": {"vb": lambda p, k, s: (STEPS["15"] if p in _TWO else STEPS["15s"])["arm_step"]["vb"](p, k, s),
                            "vbk": lambda p, k, s: "2" if p in _TWO else "3",
                            "vbsu": lambda p, k, s: "21" if p == "gg_ttbar_nlo" else "16" if p in _TWO else "16s"},
               "labels": {"vbk": r"target $V/(BK)$, 10-bit matmul"}}
# step 9 (plan loop_r step 9, D828 on V/B - U per D946): one-loop u u~ -> d d~ g, V/B - U against V/B, from scratch
# (lr_m9_*, the scratch searches' bests) and fine-tuned from the one-loop 2 -> 2 parent pretrained on the same target
# (V/B: ltu_pre_vb_L22tf32off/trial_0095, rerun dirs _rerunoff42_<s>; V/B - U: the same parent config rerun with
# V/B - U, trial_0095_rerunvbsu, fine-tunes _rerunvbsu42_<s>; m9_submit.sh), each at the V/B fine-tune search's best
# (ftLvbpropsrch). One pretraining per parent (D922); ftvb43 reads the existing V/B parent of seed 43 (_rerunoff43_<s>),
# the measured parent-retrain spread (pair ftvb_vs_ftvb43). In _ft9 a seed s + 1000 names that parent.
_DDG = "uubar_ddbarg_qcdborn_nlo"


def _ft9(kind):
    def t(p, k, s):
        sw = f"ltumk_shstd_ftLvbpropsrch{'16k' if k >= 7 else ''}_{_DDG}_d{k}"
        return f"{sw}__{best_trial(sw)}_rerun{kind}{43 if s > 1000 else 42}_{s % 1000}"
    return t


STEPS["9"] = {"procs": (_DDG,), "arms": ("vb", "vbsu", "ftvb", "ftvbsu", "ftvb43"),
              "pairs": (("vbsu", "vb"), ("ftvbsu", "ftvb"), ("ftvbsu", "vbsu"), ("ftvb", "vb"), ("ftvb", "ftvb43")),
              "tags": {"vb": lambda p, k, s: f"runs__lr_m9_vb_{p}_d{k}_s{s}",
                       "vbsu": lambda p, k, s: f"runs__lr_m9_vbsu_{p}_d{k}_s{s}",
                       "ftvb": _ft9("off"), "ftvbsu": _ft9("vbsu"), "ftvb43": lambda p, k, s: _ft9("off")(p, k, s + 1000)},
              "labels": {"vb": r"scratch, $V/B$", "vbsu": r"scratch, $V/B-U$", "ftvb": r"pretrained, $V/B$",
                         "ftvbsu": r"pretrained, $V/B-U$",
                         "ftvb43": r"pretrained, $V/B$, $s_p=43$"},
              # the D_train figures as two panels on one y axis (cold read: five arms in one panel did not read)
              "panels": ((r"from scratch", ("vb", "vbsu")), (r"pretrained", ("ftvb", "ftvbsu", "ftvb43")))}
OUT = os.path.join(HERE, "data", "matched_step%s.json")
# step 3 Part C (designs of 2026-12-05 01:39 and 2026-12-06 02:24): each K arm's lr-search best trial (seed 42, d4-d6,
# D839) against Part A's V/B best rerun at TF32 off (lr_m3t_vb, seed 42); Part B's TF32-on V/B seed-42 run (lr_m3_vb)
# drawn beside; r_D = ln(best_A,D / best_B,D) pooled over D against Part B's mean seed spread s of the same comparison
# step 2's next attempt (design rev 1 of 2026-12-06 02:24): K_mix at its own lr-search bests (3 seeds) against the
# TF32-off V/B controls (d d~: step 5's lr_m5_vb; Z Z, g g -> t t~: lr_m2t_vb), d4-d6 (D839)
STEPS["2m"] = {"procs": ("uubar_ddbar_qcdborn_nlo", "uubar_ZZ_nlo", "gg_ttbar_nlo"), "arms": ("vb", "vbkmix"),
               "pairs": (("vbkmix", "vb"),), "ks": (4, 5, 6),
               "arm_step": {"vb": lambda p, k, s: "5" if p.startswith("uubar_dd") else "2t"}}
STEPS["3c"] = {"procs": ("uubar_Zg_nlo", "v4_epem_ccxg_nlo"), "arms": ("vb", "vbon", "vbk", "vbks"),
               "pairs": (("vbk", "vb"), ("vbks", "vb"), ("vbks", "vbk")), "ks": (4, 5, 6), "seeds": (42,),
               "bar_from": "3"}
# plan loop_r step [20] (D904 "run with a fixed batch size, and the lr found", D906 "all of them"): the lr_kfac steps at
# the fixed batch B2 = choices[1] of each search, at the search's kept lr, seeds 42-44, no seed-43-parent run (D922):
# the cell's fixed-batch rerun (arm F of kit_twoloop_data step 29, read in transfer_read_batch.json) where the search
# kept another batch, else its kept-trial rerun (arm K), which ran at B2
_FB = os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "transfer_read_batch.json")
_BC = os.path.join(ROOT, "analysis", "hp_defaults", "data", "batch_choice.json")
_B2 = {}


def _at_b2(fam, pre="lr_kfac_", k16=True, bstar=False):
    """tags function of search family <pre><fam>[16k]_<proc>_d<k> (16k at d7, d8 when k16): its run at B2 and seed s; a
    cell with no search in batch_choice.json or no B2 run gives a tag no read holds, so it is listed missing. bstar: its
    run at the search's own batch B* instead (arm K, the same rerun path and seed draw as the B2 run)."""
    def t(p, k, s):
        if not _B2:
            _B2["choice"] = {x["sweep"]: x for x in json.load(open(_BC))["searches"]}
            for r in json.load(open(_FB)):
                if not r["p43"]:
                    _B2.setdefault((r["sweep"], r["seed"]), {})[r["arm"]] = r["tag"]
        sw = f"{pre}{fam}{'16k' if k16 and k >= 7 else ''}_{p}_d{k}"
        c = _B2["choice"].get(sw)
        if c is None:
            return f"{sw}__no_batch_choice_s{s}"
        arm = "K" if bstar or c["best_batch"] == c["choices"][1] else "F"
        return _B2.get((sw, s), {}).get(arm, f"{sw}__no_{arm}_run_s{s}")
    t.args = (fam, pre, k16)
    return t


_VB2 = _at_b2("scrvb")
STEPS["3cB2"] = {"procs": STEPS["3c"]["procs"], "arms": ("vb", "vbk", "vbks"), "pairs": STEPS["3c"]["pairs"],
                 "ks": (4, 5, 6), "tags": {"vb": _VB2, "vbk": _at_b2("vbk_scrvb"), "vbks": _at_b2("vbksoft_scrvb")}}
STEPS["17sB2"] = {"procs": STEPS["17s"]["procs"], "arms": ("vb", "vbklo"), "pairs": STEPS["17s"]["pairs"],
                  "ks": (4, 5, 6), "tags": {"vb": _VB2, "vbklo": _at_b2("vbkl_scrvb")}}
STEPS["20sB2"] = {"procs": STEPS["20s"]["procs"], "arms": ("vb", "vbslo"), "pairs": STEPS["20s"]["pairs"],
                  "ks": (4, 5, 6), "tags": {"vb": _VB2, "vbslo": _at_b2("vbsl_scrvb")}}
# the best-against-best steps on loop_r's own ltumk_shstd_* searches (matched_runs.py k_configs), at B2 the same way
_LB2 = _at_b2("scrvb", "ltumk_shstd_")
for _st, _arm, _fam in (("2m", "vbkmix", "scrvbk"), ("13", "vbthr", "scrvbthr"), ("17", "vbklo", "scrvbkl"),
                        ("23", "vbsuo", "scrvbsu")):
    STEPS[_st + "B2"] = {"procs": STEPS[_st]["procs"], "arms": ("vb", _arm), "pairs": STEPS[_st]["pairs"],
                         "ks": STEPS[_st].get("ks", KS), "tags": {"vb": _LB2, _arm: _at_b2(_fam, "ltumk_shstd_", _fam != "scrvbthr")}}
STEPS["20B2"] = {"procs": STEPS["20"]["procs"], "arms": ("vb", "vbsuo", "vbslo"), "pairs": STEPS["20"]["pairs"],
                 "ks": STEPS["20"]["ks"], "tags": {"vb": _LB2, "vbsuo": _at_b2("scrvbsu", "ltumk_shstd_"),
                                                   "vbslo": _at_b2("scrvbsl", "ltumk_shstd_")}}
# each B2 step's same comparison at B*, every arm its search's K rerun (step [20]'s left panels: same path as B2)
for _st in [x for x in STEPS if x.endswith("B2")]:
    STEPS[_st[:-2] + "Bs"] = dict(STEPS[_st], tags={a: _at_b2(*f.args, bstar=True) for a, f in STEPS[_st]["tags"].items()})
W, N = (335.0, 355.0), ((295.0, 335.0), (355.0, 395.0))          # step 12: 2 m_t window and its neighbours (GeV)
WC, NC = (585.0, 605.0), ((545.0, 585.0), (605.0, 645.0))        # its control, no internal threshold


def best_trial(sweep):
    """The lowest-val_loss observed trial of a driven search (sweeps_local/<sweep>/driver_state.json): 'trial_NNNN'."""
    tr = json.load(open(os.path.join(ROOT, "sweeps_local", sweep, "driver_state.json")))["trials"]
    tr = [t for t in (tr.values() if isinstance(tr, dict) else tr) if t.get("val_loss") is not None]
    return "trial_%04d" % min(tr, key=lambda t: t["val_loss"])["hp_idx"]


def tag(step, arm, proc, k, s):
    if arm in STEPS[step].get("tags", {}):   # an arm launched outside matched_runs.py (None: not run at this seed)
        return STEPS[step]["tags"][arm](proc, k, s)
    if step == "3c":
        if arm in ("vb", "vbon"):
            return f"runs__lr_m{'3t' if arm == 'vb' else '3'}_vb_{proc}_d{k}_s{s}"
        sw = f"lr_kfac_{'vbk' if arm == 'vbk' else 'vbksoft'}_scrvb_{proc}_d{k}"
        return f"{sw}__{best_trial(sw)}"
    st = STEPS[step].get("arm_step", {}).get(arm, step)
    t = f"runs__lr_m{st(proc, k, s) if callable(st) else st}_{arm}_{proc}_d{k}_s{s}"
    # step 15/15s K_L reruns at >= f8e7d1af6 (c, a fitted on the run's own train rows) live under _r2 dirs
    return t + "_r2" if t[6:] in R2 or arm == "vbkl" else t


# step 13 reruns resubmitted under new dirs: the quota-killed attempts' partial dirs blocked the old names
R2 = {f"lr_m13_vbthr_uubar_ddbar_qcdborn_nlo_{c}" for c in ("d6_s42", "d6_s44", "d7_s42", "d7_s43", "d7_s44",
                                                          "d8_s42", "d8_s43", "d8_s44")}


def dot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def regions(proc, mom, pdg):
    """{name: per-event variable} of the process's limits (invariants of the stored momenta)."""
    p = mom
    s = dot(p[:, 0] + p[:, 1], p[:, 0] + p[:, 1])
    out = {"sqrt_shat": np.sqrt(s)}
    if proc == "uubar_ddbar_qcdborn_nlo":
        t, u = dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2]), dot(p[:, 0] - p[:, 3], p[:, 0] - p[:, 3])
        out["min_sij_over_s"] = np.minimum(np.abs(t), np.abs(u)) / s
    elif proc == "uubar_ZZ_nlo":
        out["ln_s_over_t"] = np.log(s / np.abs(dot(p[:, 0] - p[:, 2], p[:, 0] - p[:, 2])))
    elif proc == "gg_ttbar_nlo":
        m2 = dot(p[:, 2], p[:, 2])
        out["beta"] = np.sqrt(np.clip(1 - 4 * m2 / s, 0, None))
    elif proc in ("uubar_Zg_nlo", "v4_epem_ccxg_nlo", _DDG):
        g = int(np.flatnonzero(np.asarray(pdg) == 21)[0])
        out["x_g"] = 2 * dot(p[:, g], p[:, 0] + p[:, 1]) / s
    if proc == _DDG:   # the smallest final-pair or gluon-beam invariant over s_hat (loop_transfer_uudd par:uuddg-split)
        inv = [np.abs(dot(p[:, i] + p[:, j], p[:, i] + p[:, j])) for i in range(2, 5) for j in range(i + 1, 5)] \
            + [np.abs(2 * dot(p[:, a], p[:, 4])) for a in (0, 1)]
        out["y_min"] = np.min(inv, axis=0) / s
    return out


def equal_count(x, ad, n=12):
    e = np.quantile(x, np.linspace(0, 1, n + 1))
    i = np.clip(np.digitize(x, e[1:-1]), 0, n - 1)
    return [float(np.median(x[i == b])) for b in range(n)], [float(np.median(ad[i == b])) for b in range(n)]


def window_med(x, ad, w):
    m = np.zeros(len(x), bool)
    for lo, hi in (w if isinstance(w[0], tuple) else (w,)):
        m |= (x >= lo) & (x < hi)
    return float(np.median(ad[m])), int(m.sum())


def collect(step):
    st = STEPS[step]
    args = [f"{t}@{p}" for p in st["procs"] for a in st["arms"] for k in KS for s in st.get("seeds", SEEDS)
            if (t := tag(step, a, p, k, s))]
    env = dict(os.environ, LTR_SITE=os.environ.get("LTR_SITE", "jeanzay"))
    subprocess.run([sys.executable, T.__file__, "collect", *args], check=True, env=env)


def compare(cells, a, b, key):
    """The design's pooled-over-D comparison of arm a against arm b on cells[arm][k][key] = {seed: value}."""
    r, sp = [], []
    for k in KS:
        A, B = cells.get(a, {}).get(k, {}).get(key), cells.get(b, {}).get(k, {}).get(key)
        if not A or not B or len(A) < 3 or len(B) < 3:
            continue
        r.append(np.log(np.median(list(A.values())) / np.median(list(B.values()))))
        sp.append(max(np.log(max(v.values()) / min(v.values())) for v in (A, B)))
    if not r:
        return None
    mr, ms = float(np.mean(r)), float(np.mean(sp))
    # step 15's read (design rev 2): the paired ln ratio per (D, seed), its mean against 2 standard errors
    x = [np.log(cells[a][k][key][s] / cells[b][k][key][s]) for k in KS
         if cells.get(a, {}).get(k, {}).get(key) and cells.get(b, {}).get(k, {}).get(key)
         for s in cells[a][k][key] if s in cells[b][k][key]]
    pm, se = (float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (None, None)
    return {"mean_r": mr, "mean_s": ms, "n_D": len(r),
            "verdict": f"{a} better" if mr < -ms else f"{a} worse" if mr > ms else "level",
            "paired_mean": pm, "paired_se": se, "n_pairs": len(x),
            "paired_verdict": None if pm is None else f"{a} better" if pm < -2 * se else f"{a} worse" if pm > 2 * se else "level"}


def compare_bar(cells, a, b, key, ms):
    """Part C's read: one seed per arm, r_D = ln(A_D / B_D), mean_D r_D against the bar ms (Part B's mean seed spread)."""
    r = [np.log(cells[a][k][key][s] / cells[b][k][key][s]) for k in cells.get(a, {})
         if cells.get(b, {}).get(k, {}).get(key) and cells[a][k].get(key)
         for s in cells[a][k][key] if s in cells[b][k][key] and cells[a][k][key][s] and cells[b][k][key][s]]
    if not r or ms is None:
        return None
    mr = float(np.mean(r))
    return {"mean_r": mr, "mean_s": ms, "n_D": len(r), "r_D": [float(x) for x in r],
            "verdict": f"{a} better" if mr < -ms else f"{a} worse" if mr > ms else "level"}


def floored_rows(z, t):
    """Run t's events whose raw truth was the sign head's abslog floor (transfer_read collect's mask). Only a rebuilt-truth
    read has them: an exact one scores each event's own V/B, so its mask is all False, not the floor's rows."""
    assert T.kind_of(z, t) == "rebuilt", f"{t}: the floored rows need the rebuilt truth's read"
    return np.asarray(z[f"{t}/floored"], bool)


def read(step):
    z = np.load(T.NPZ)
    st = STEPS[step]
    res = {"src": f"analysis/loop_r/matched.py read --step {step}", "procs": {}, "missing": []}
    kinds = []   # the truth each run's raw_truth scored (the floored mask exists only on "rebuilt")
    for proc in st["procs"]:
        cells = {}   # arm -> k -> key -> {seed: value}
        bins = {}
        for a in st["arms"]:
            for k in KS:
                for s in st.get("seeds", SEEDS):
                    t = tag(step, a, proc, k, s)
                    if t is None:
                        continue
                    if f"{t}/vt" not in z.files:
                        res["missing"].append(t)
                        continue
                    assert str(z[f"{t}/raw"]) == "V/B", (t, str(z[f"{t}/raw"]))
                    kinds.append(T.kind_of(z, t))
                    vt, vp, b = z[f"{t}/vt"], z[f"{t}/vp"], z[f"{t}/born"]
                    ad = np.abs(np.log(np.abs(vp) / np.abs(vt)))
                    c = cells.setdefault(a, {}).setdefault(k, {})
                    m = T.measures(vt, vp, b)
                    c.setdefault("bulk", {})[s] = m["med_abs_ln"]
                    c.setdefault("mse_ln", {})[s] = m["mse_ln"]
                    reg = regions(proc, z[f"{t}/mom"], z[f"{t}/pdg"])
                    for rn, x in reg.items():
                        xs, meds = equal_count(x, ad)
                        bins.setdefault(rn, xs)
                        for i, v in enumerate(meds):
                            c.setdefault(f"{rn}/{i}", {})[s] = v
                    if proc == "uubar_ddbar_qcdborn_nlo":   # the 2 m_t window itself (step 5's read)
                        c.setdefault("W_2mt", {})[s] = window_med(reg["sqrt_shat"], ad, W)[0]
                        x = reg["sqrt_shat"]   # 10-GeV bins around 2 m_t (step 12's contrast, step 5's arms)
                        e = np.arange(245.0, 446.0, 10.0)
                        i = np.digitize(x, e) - 1
                        for j in range(len(e) - 1):
                            c.setdefault(f"shat10/{j}", {})[s] = float(np.median(ad[i == j])) if (i == j).any() else None
                    if step == "2" and proc == "uubar_ddbar_qcdborn_nlo" and a == "vb":   # step 12's contrast
                        # read with and without the events whose truth was the sign head's abslog floor (|V/B| below
                        # the train pool's 1% quantile), which pile up where V/B crosses zero, near 2 m_t
                        fl = floored_rows(z, t)
                        for sfx, keep in (("", np.ones(len(ad), bool)), ("_nofloor", ~fl)):
                            x, a_ = reg["sqrt_shat"][keep], ad[keep]
                            (mw, nw), (mn, nn) = window_med(x, a_, W), window_med(x, a_, N)
                            (mwc, _), (mnc, _) = window_med(x, a_, WC), window_med(x, a_, NC)
                            c.setdefault("ln_rho" + sfx, {})[s] = float(np.log(mw / mn))
                            c.setdefault("ln_rho_C" + sfx, {})[s] = float(np.log(mwc / mnc))
                            c.setdefault("n_W_N" + sfx, {})[s] = [nw, nn]
                        x = reg["sqrt_shat"]
                        c.setdefault("n_floored_W_N_C", {})[s] = [int((fl & m).sum()) for m in (
                            (x >= W[0]) & (x < W[1]), ((x >= N[0][0]) & (x < N[0][1])) | ((x >= N[1][0]) & (x < N[1][1])),
                            (x >= WC[0]) & (x < WC[1]))]
        keys = sorted({key for a in cells for k in cells[a] for key in cells[a][k]
                       if not key.startswith(("ln_rho", "n_W_N", "n_floored", "shat10/"))})
        if st.get("bar_from"):
            B = json.load(open(OUT % st["bar_from"]))["procs"][proc]["comparison"]
            comp = {f"{a}_vs_{b}": {key: compare_bar(cells, a, b, key, (B.get(f"{a}_vs_{b}", {}).get(key) or {}).get("mean_s"))
                                    for key in keys} for a, b in st["pairs"]}
        else:
            comp = {f"{a}_vs_{b}": {key: compare(cells, a, b, key) for key in keys} for a, b in st["pairs"]}
        out = {"bins_x": bins, "comparison": comp,
               "cells": {a: {str(k): v for k, v in d.items()} for a, d in cells.items()}}
        if step == "2" and proc == "uubar_ddbar_qcdborn_nlo" and "vb" in cells:
            out["step12"] = {"n_floored_W_N_C": {f"d{k}/s{s}": v for k in KS
                                                 for s, v in cells["vb"].get(k, {}).get("n_floored_W_N_C", {}).items()}}
            for sfx in ("", "_nofloor"):
                lr = [v for k in KS for v in cells["vb"].get(k, {}).get("ln_rho" + sfx, {}).values()]
                lc = [v for k in KS for v in cells["vb"].get(k, {}).get("ln_rho_C" + sfx, {}).values()]
                if lr and lc:
                    half = float((np.quantile(lc, 0.84) - np.quantile(lc, 0.16)) / 2)
                    d = float(np.median(lr) - np.median(lc))
                    out["step12"]["all" if not sfx else "floor_left_out"] = {
                        "n_runs": len(lr), "median_ln_rho": float(np.median(lr)), "median_ln_rho_C": float(np.median(lc)),
                        "noise_half_width": half, "raised": d > half}
            # YES (step 5 goes) only when raised with the floored events left out too (design reviewer's FIX, 2026-12-05)
            out["step12"]["verdict"] = ("raised at 2 m_t" if all(out["step12"].get(k, {}).get("raised")
                                                                 for k in ("all", "floor_left_out")) else "not raised")
        res["procs"][proc] = out
    res["truth_kinds"] = sorted(set(kinds))   # recorded: vt is the pool's own V; only the floored rows need "rebuilt"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT % step, "w"), indent=1)
    for proc, o in res["procs"].items():
        for pair, d in o["comparison"].items():
            bulk = d.get("bulk")
            print(f"{proc} {pair} bulk: {bulk}")
            worse = [key for key, v in d.items() if v and v["verdict"].endswith("worse")]
            print(f"   regions worse: {worse}")
        if "step12" in o:
            print(f"{proc} step 12: {o['step12']}")
    print(f"missing {len(res['missing'])}: {res['missing'][:6]}")


FIG = os.path.join(HERE, "figs")
LAB = {"uubar_ddbar_qcdborn_nlo": r"$u\bar u\to d\bar d$", "uubar_ZZ_nlo": r"$u\bar u\to ZZ$",
       "gg_ttbar_nlo": r"$gg\to t\bar t$", "uubar_Zg_nlo": r"$u\bar u\to Zg$", "v4_epem_ccxg_nlo": r"$e^{+}\!e^{-}\to c\bar c g$", _DDG: r"$u\bar u\to d\bar d g$"}
ARM = {"vb": {"label": r"target $V/B$", "color": "blue", "marker": "o"},
       "vbk": {"label": r"target $V/(BK)$", "color": "vermillion", "marker": "s"},
       "vbks": {"label": r"target $V/(BK_{\rm soft})$", "color": "green", "marker": "^"},
       "vbkmix": {"label": r"target $V/(BK_{\rm mix})$", "color": "vermillion", "marker": "s"},
       "vbon": {"label": r"$V/B$, 10-bit matmul", "color": "grey", "marker": "v"},
       "vbkl": {"label": r"target $V/(BK_L)$", "color": "vermillion", "marker": "s"},
       "vbklo": {"label": r"target $V/(BK_L)$", "color": "vermillion", "marker": "s"},
       "vbsu": {"label": r"target $V/B-U$", "color": "green", "marker": "^"},
       "vbsl": {"label": r"target $V/B-c-\sum_k a_kU_k$", "color": "vermillion", "marker": "s"},
       "vbsuf": {"label": r"target $V/B-U_{\rm full}$", "color": "vermillion", "marker": "s"},
       "vbsuo": {"label": r"target $V/B-U$", "color": "green", "marker": "^"},
       "vbslo": {"label": r"target $V/B-c-\sum_k a_kU_k$", "color": "vermillion", "marker": "s"},
       "vbthr": {"label": r"$V/B$, input $s_{t\bar t}-4m_t^2$", "color": "green", "marker": "D"},
       # step 9's fine-tunes (labels from STEPS["9"])
       "ftvb": {"color": "blue", "marker": "s"}, "ftvbsu": {"color": "vermillion", "marker": "D"},
       "ftvb43": {"color": "grey", "marker": "v"}}
# region variable -> (axis label, drawn as log10 of it)
RVAR = {"sqrt_shat": (r"$\sqrt{\hat s}$ [GeV]", False),
        "min_sij_over_s": (r"$\log_{10}(\min(|t|,|u|)/\hat s)$", True),
        "ln_s_over_t": (r"$\ln(\hat s/|t|)$", False),
        "beta": (r"$\log_{10}\beta$, $\beta=\sqrt{1-4m_t^2/\hat s}$", True),
        "x_g": (r"$x_g=2p_g\cdot(p_1+p_2)/\hat s$", False),
        "y_min": (r"$\log_{10}y$, $y=\min(\min_{ij}s_{ij},\min_a 2p_a\cdot p_g)/\hat s$", True)}
YLAB = r"$\mathrm{med}\,|\ln(|V|_{\rm pred}/|V|_{\rm true})|$"
MSE = r"MSE$(\ln|V|)$"
DLAB = r"training events $D_{\rm train}$"


def _med(vals):
    """(3-seed median, [median - min, max - median]) of {seed: value}; None for a cell no seed reached (an arm or D the
    step does not have). A cell with some but not all of SEEDS finite is refused, never drawn as a 3-seed point."""
    v = np.asarray([np.nan if x is None else x for x in vals.values()], float)
    if not len(v) or all(x is None for x in vals.values()):   # no seed reached it, or a bin empty in every seed
        return None
    if len(v) < len(SEEDS) or not np.isfinite(v).all():
        raise ValueError(f"cell with {int(np.isfinite(v).sum())} of {len(SEEDS)} seeds finite: {vals}")
    m = float(np.median(v))
    return m, [m - float(v.min()), float(v.max()) - m]


def _draw(spec, base):
    os.makedirs(FIG, exist_ok=True)
    spec["out"] = os.path.join(FIG, base)
    path = spec["out"] + ".spec.json"
    json.dump(spec, open(path, "w"), indent=1)
    if subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path]).returncode and \
            spec.get("legend") == "lower left":
        # a falling curve whose low-D points fill the lower left: room grows a log axis off the canvas (step 16 Z Z MSE)
        spec["legend"] = "upper right"
        json.dump(spec, open(path, "w"), indent=1)
        subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), path], check=True)


def plot(step):
    """The step's figures (tools/plot.py specs, figs/m<step>_*): per process, med|ln| and MSE(ln|V|) against D_train
    (3-seed median, bars min to max over seeds); per region variable at D_train = 10^2 and 10^4, med|ln| in the 12
    equal-count bins; true against predicted ln|V/B| and |V|-weighted region-variable histograms at the same two D_train
    (the 3 seeds' test events pooled); step 2: step 12's med|ln| in 10-GeV sqrt(s_hat) bins of the V/B arm per D_train."""
    R = json.load(open(OUT % step))
    st = STEPS[step]
    z = np.load(T.NPZ)
    arms = {a: {**ARM[a], **({"label": st["labels"][a]} if a in st.get("labels", {}) else {})} for a in st["arms"]}
    for proc, o in R["procs"].items():
        C = o["cells"]
        for key, yl, nm in (("bulk", YLAB, "med"), ("mse_ln", MSE, "mse")):
            recs = []
            for a in st["arms"]:
                for k in KS:
                    v = _med(C.get(a, {}).get(str(k), {}).get(key, {}))
                    if v:
                        recs.append({"arm": a, "x": 10 ** (k / 2), "y": v[0], **({"yerr": v[1]} if len(SEEDS) > 1 else {})})   # one seed: no spread to draw
            if st.get("panels"):   # one panel per arm group, the y range on the data (lowest bar end / 1.5 to highest x 1.5)
                for r in recs:
                    r["panel"] = next(i for i, (_, g) in enumerate(st["panels"]) if r["arm"] in g)
                lo = min(r["y"] - r.get("yerr", [0, 0])[0] for r in recs) / 1.5
                hi = max(r["y"] + r.get("yerr", [0, 0])[1] for r in recs) * 1.5
                _draw({"kind": "panels", "records": recs, "arms": arms, "xlabel": DLAB, "ylabel": yl, "xscale": "log",
                       "yscale": "log", "ylim": [lo, hi], "fixed_y": True, "legend_each": True, "legend": "lower left",
                       "panels": [{"label": f"{LAB[proc]}, {t}"} for t, _ in st["panels"]]}, f"m{step}_{nm}_vs_D_{proc}")
                continue
            _draw({"kind": "metric", "records": recs, "arms": arms, "process": LAB[proc], "xlabel": DLAB,
                   "ylabel": yl, "xscale": "log", "yscale": "log", "legend": "lower left", "room": True},
                  f"m{step}_{nm}_vs_D_{proc}")
        for rn, xs in o["bins_x"].items():
            lab, lg = RVAR[rn]
            for k in (KS[0], KS[-1]):   # the step's smallest and largest D_train
                recs = []
                for a in st["arms"]:
                    c = C.get(a, {}).get(str(k), {})
                    for i, x in enumerate(xs):
                        v = _med(c.get(f"{rn}/{i}", {}))
                        if v:
                            recs.append({"arm": a, "x": float(np.log10(x)) if lg else x, "y": v[0], **({"yerr": v[1]} if len(SEEDS) > 1 else {})})   # one seed: no spread to draw
                if recs:
                    xr = [r["x"] for r in recs]   # x_g ends at 1 on Z g: ticks inside the range keep '1.0' off the edge
                    tk = {"xticks": [t for t in (0.2, 0.4, 0.6, 0.8) if min(xr) <= t < max(xr)]} if rn == "x_g" else {}
                    if st.get("panels"):   # the arm groups side by side on one y axis, as the D_train figure
                        for r in recs:
                            r["panel"] = next(i for i, (_, g) in enumerate(st["panels"]) if r["arm"] in g)
                        _draw({"kind": "panels", "records": recs, "arms": arms, "xlabel": lab, "ylabel": YLAB,
                               "yscale": "log", "legend_each": True, "legend": "lower left",
                               "panels": [{"label": f"{LAB[proc]}, {t}",
                                           **({"xticks": tk["xticks"], "xticklabels": [f"{t:g}" for t in tk["xticks"]]}
                                              if tk else {})} for t, _ in st["panels"]]},
                              f"m{step}_region_{proc}_{rn}_d{k}")
                        continue
                    _draw({"kind": "metric", "records": recs, "arms": arms, "process": LAB[proc], "xlabel": lab,
                           "ylabel": YLAB, "yscale": "log", "room": True, **tk}, f"m{step}_region_{proc}_{rn}_d{k}")
        for k in (KS[0], KS[-1]):   # the step's smallest and largest D_train
            ev = {}   # arm -> (V_true, V_pred, B, mom, pdg) pooled over seeds
            for a in st["arms"]:
                ts = [tag(step, a, proc, k, s) for s in SEEDS if f"{tag(step, a, proc, k, s)}/vt" in z.files]
                if ts:
                    ev[a] = [np.concatenate([z[f"{t}/{f}"] for t in ts]) for f in ("vt", "vp", "born", "mom")] + \
                            [z[f"{ts[0]}/pdg"]]
            if not ev:
                continue
            reg = {a: regions(proc, e[3], e[4]) for a, e in ev.items()}
            vars_ = {"lnvb": ({a: (np.log(np.abs(e[0] / e[2])), np.log(np.abs(e[1] / e[2])), None) for a, e in ev.items()},
                              r"$\ln|V/B|$", None, None)}
            vbar = float(np.mean(np.abs(next(iter(ev.values()))[0])))   # weights in events of mean |V_true|
            for rn in reg[next(iter(reg))]:
                lab, lg = RVAR[rn]
                vars_[rn] = ({a: ((np.log10(reg[a][rn]) if lg else reg[a][rn]),) * 2 + ((np.abs(e[0]) / vbar, np.abs(e[1]) / vbar),)
                              for a, e in ev.items()}, lab, r"$\Sigma=\sum|V|/\langle|V_{\rm true}|\rangle$",
                             r"$\Sigma_{\rm pred}/\Sigma_{\rm true}$")
            for vn, (d, xl, yl, rl) in vars_.items():
                # edges on the union of the truth's and every prediction's range (figure rules), 40 bins
                allx = np.concatenate([np.concatenate(v[:2]) for v in d.values()])
                allx = allx[np.isfinite(allx)]
                edges = np.linspace(allx.min(), allx.max(), 41)
                recs = []
                for a, (xt, xp, w) in d.items():
                    wt, wp = (None, None) if w is None else w
                    recs.append({"arm": a, "edges": edges.tolist(),
                                 "truth": np.histogram(xt, edges, weights=wt)[0].tolist(),
                                 "pred": np.histogram(xp, edges, weights=wp)[0].tolist()})
                # steps with arm groups: one figure per group (histograms carry no marker, so two blue arms read as one)
                groups = [(f"_{t.split()[-1]}", g) for t, g in st["panels"]] if st.get("panels") else [("", st["arms"])]
                for sfx, g in groups:
                    spec = {"kind": "truepred", "records": [r for r in recs if r["arm"] in g], "arms": arms,
                            "process": LAB[proc], "xlabel": xl, "log_ratio": True,
                            # the event-count legend runs into an upper-right label (cold read of m9 lnvb, 2026-12-15)
                            **({"process_loc": "lower right", "legend_pt": "min"} if vn == "lnvb" and st.get("panels") else {})}
                    if yl:
                        spec.update(ylabel=yl, ratio_label=rl)
                    _draw(spec, f"m{step}_truepred_{proc}_{vn}_d{k}{sfx}")
        if step in ("5", "13"):   # the threshold input against V/B: in the 2 m_t window against D_train, and 10-GeV bins around it
            recs = []
            for a in st["arms"]:
                for k in KS:
                    v = _med(C.get(a, {}).get(str(k), {}).get("W_2mt", {}))
                    if v:
                        recs.append({"arm": a, "x": 10 ** (k / 2), "y": v[0], **({"yerr": v[1]} if len(SEEDS) > 1 else {})})   # one seed: no spread to draw
            _draw({"kind": "metric", "records": recs, "process": LAB[proc], "arms": arms,
                   "xlabel": DLAB, "ylabel": YLAB, "xscale": "log", "yscale": "log"}, f"m{step}_W2mt_vs_D_{proc}")
            cen = np.arange(250.0, 441.0, 10.0)
            for k in (KS[0], KS[-1]):   # the step's smallest and largest D_train
                recs = []
                for a in st["arms"]:
                    c = C.get(a, {}).get(str(k), {})
                    for j, x in enumerate(cen):
                        v = _med(c.get(f"shat10/{j}", {}))
                        if v:
                            recs.append({"arm": a, "x": x, "y": v[0], **({"yerr": v[1]} if len(SEEDS) > 1 else {})})   # one seed: no spread to draw
                _draw({"kind": "metric", "records": recs, "process": LAB[proc], "process_loc": "lower right",
                       "arms": arms,
                       "xspan": {"lo": W[0], "hi": W[1], "label": r"$|\sqrt{\hat s}-2m_t|<10$ GeV"},
                       "xlabel": r"$\sqrt{\hat s}$ [GeV]", "ylabel": YLAB, "yscale": "log", "room": True},
                      f"m{step}_shat10_{proc}_d{k}")
        if step == "2" and proc == "uubar_ddbar_qcdborn_nlo":   # step 12: the V/B arm's error around 2 m_t
            cen = np.arange(250.0, 441.0, 10.0)
            recs = []
            for k in KS:
                c = C.get("vb", {}).get(str(k), {})
                for j, x in enumerate(cen):
                    v = _med(c.get(f"shat10/{j}", {}))
                    if v:
                        recs.append({"arm": f"d{k}", "x": x, "y": v[0], **({"yerr": v[1]} if len(SEEDS) > 1 else {})})   # one seed: no spread to draw
            cols = ["#%02x%02x%02x" % tuple(int(255 * t) for t in __import__("matplotlib").cm.viridis(f)[:3])
                    for f in np.linspace(0.1, 0.88, len(KS))]
            # process label below: the shaded window's legend entry is too long to share the top edge with it
            _draw({"kind": "metric", "records": recs, "process": LAB[proc], "process_loc": "lower right",
                   "arms": {f"d{k}": {"label": None, "color": cols[i], "marker": "o"} for i, k in enumerate(KS)},
                   "cbar": {"label": DLAB, "colors": cols, "ticklabels": [f"$10^{{{k / 2:g}}}$" for k in KS]},
                   "xspan": {"lo": W[0], "hi": W[1], "label": r"$|\sqrt{\hat s}-2m_t|<10$ GeV"},
                   "xlabel": r"$\sqrt{\hat s}$ [GeV]", "ylabel": YLAB, "yscale": "log", "room": True},
                  "m2_step12_shat10_vb")


TRUTHCHECK = r'''
import glob, json, os, sys
import numpy as np
out = {}
for arg in sys.argv[1:]:
    t, probe = arg.split("@")
    f = next((g for g in (os.path.join(os.environ["SCRATCH"], "zz_delta", t + x, "preds_test.npz") for x in ("", "_r1"))
              if os.path.exists(g)), None)
    if f is None:
        continue
    z = np.load(f)
    tr, pr, row = z["raw_truth"].ravel(), z["raw_pred"].ravel(), z["pool_row"].ravel()
    off = z["offset"].ravel().astype(np.float64) if "offset" in z.files else np.zeros(len(tr))
    rec = {"pool": None, "dtype_truth": str(tr.dtype), "dtype_pred": str(pr.dtype), "n": int(len(tr))}
    for p in sorted(glob.glob(os.path.join(os.environ["DATA_DIR"], "**", probe + "_*test*amplitudes.npy"), recursive=True)):
        a = np.load(p, mmap_mode="r")
        bp = p[:-4] + ".born.npy"
        if a.shape[0] <= row.max() or not os.path.exists(bp):
            continue
        vb = np.asarray(a[row, -1], np.float64) / np.load(bp)[row].astype(np.float64)
        d = np.abs(tr.astype(np.float64) - vb) / np.abs(vb)
        tsp = np.isclose(tr.astype(np.float64) - off, vb - off, rtol=1e-5, atol=0)   # transfer_read's T-space match
        if tsp.mean() < 0.95:
            continue
        # the prediction's own float storage: one ulp of the stored raw V/B over |V/B|
        up = np.spacing(np.abs(pr)).astype(np.float64) / np.abs(vb)
        rec.update(pool=os.path.basename(p), n_off_1e4=int((d > 1e-4).sum()), n_off_1e4_tmatched=int(((d > 1e-4) & tsp).sum()),
                   rel_med=float(np.median(d)), rel_max=float(d.max()), n_pred_ulp_1e4=int((up > 1e-4).sum()),
                   off_over_vb_med=float(np.median(np.abs(off) / np.abs(vb))))
        break
    out[t] = rec
print("TRUTHCHECK " + json.dumps(out))
'''


def truthcheck(step):
    """Offset arms (data.target_loop_subtract) only: each run's saved raw truth (preds_test.npz) against the pool's exact
    V/B per event, |raw - V/B|/|V/B| > 1e-4 counted (n_off_1e4; _tmatched: among rows transfer_read matches in T space,
    i.e. not the abslog floor), and the stored prediction's own float ulp over |V/B| above 1e-4 (n_pred_ulp_1e4).
    CC CPU job (site_python): call again once it has ended. -> data/truthcheck_step<N>.json"""
    from common.readers import site_python
    st = STEPS[step]
    args = [f"{tag(step, a, p, k, s)}@{p}" for p in st["procs"] for a in st["arms"] if a != "vb" for k in KS for s in SEEDS]
    # LTR_EVDIR: the $SCRATCH dir of the eval-only reads, as transfer_read (steps 22/23 read on CC from zz_delta_jz)
    got = site_python(TRUTHCHECK.replace('"zz_delta"', repr(os.environ.get("LTR_EVDIR", "zz_delta"))), args, "TRUTHCHECK", site=os.environ.get("LTR_SITE", "ccin2p3"))
    res = {"src": f"analysis/loop_r/matched.py truthcheck --step {step}", "asked": len(args), "runs": got}
    json.dump(res, open(os.path.join(HERE, "data", f"truthcheck_step{step}.json"), "w"), indent=1)
    tot = sum(r.get("n_off_1e4", 0) for r in got.values())
    print(f"step {step}: {len(got)} of {len(args)} runs found, {sum(r['pool'] is not None for r in got.values())} matched "
          f"a pool; events off by > 1e-4: {tot}; runs with any: {sum(r.get('n_off_1e4', 0) > 0 for r in got.values())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("collect", "read", "plot", "truthcheck"))
    ap.add_argument("--step", choices=STEPS, required=True)
    a = ap.parse_args()
    KS, SEEDS = STEPS[a.step].get("ks", KS), STEPS[a.step].get("seeds", SEEDS)   # module globals: Part C's d4-d6, seed 42
    {"collect": collect, "read": read, "plot": plot, "truthcheck": truthcheck}[a.what](a.step)
