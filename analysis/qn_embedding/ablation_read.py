#!/usr/bin/env python3
"""Plan qn_embedding, the encoding ablation at catalog_case's large-width catalog_v4 cell (design passed 2026-12-13,
`python3 tools/plan.py show qn_embedding`; D630, D633): does each particle-encoding entry earn its place, and do
quantum numbers beat per-species tokens inside the SM.

Arms (seed 42, one pretraining each, D922): the controls catcase_v4_qn_large_s42 (all quantum numbers) and
catcase_v4_pid_large_s42 (tokenizer one-hot of the PDG id), and four pretrainings that differ from them only in
data.drop_properties / data.species_onehot (sweep/sweep_config_qnabl_v4_*_large.yaml): (b) no_BL, (d) no_BL_spin
against the QN control; (e) species, (f) species_mass against the pID control.
Measure (D636): per probe m = median |ln(|M|^2_pred/|M|^2_true)|, MSE(ln|M|^2) beside, at the final model after the
sigma fit (D276): zero shot from each run's catcase_read folder ($SCRATCH/zz_catcase_read_runs_<run>/<axis>/<probe>.npz,
scripts/job_catalog_v3_short.sh catcase_read, test split, 1e4 events), groups as interp_read.py (b-free, 'both' only,
D646, D834) plus H3 (every held-out class with an external top at its physical 172.5 GeV; training holds the top only at
50, 300 and 600 GeV, recipes/select_catalog_v4.py:21; every probe of the folder) and the training processes' own test split
(runs/<run>/sigma_stage/preds_test.npz, pp and e+e- apart; the two BSM training families thdm_, zp_ are in neither).
Per comparison and group: D = median over probes of log10(m_arm/m_ref), paired probe-bootstrap 95% interval (10000
resamples); WORSE (BETTER) when the interval widened on each side by the group's band (interp_read.band: the measured
catalog_v4 seed-pair spread; H3 its own axis spread; training split the hard regions' band, a stand-in) lies wholly
above (below) 0, else LEVEL. The design's outcome rules are applied in decisions().
Figures: per group the per-probe m of every arm (box, interp_box's layout), and for 3 probes per group (the 16/50/84%
quantiles of the mean of the four arm-against-control log ratios) the Delta histogram and true against predicted
log10|M|^2 and sqrt(s_hat) (zero-shot groups only: the training split's npz holds no momenta).

    python analysis/qn_embedding/ablation_read.py read [--as ARM=RUN ...] [--out NAME]
        a CPU job on CC (the first call submits, the same call again once it ended reads it) -> out/<NAME>.json, figs
        --as replaces an arm's run (the self-check: --as no_BL=catcase_v4_qn_large_s42 ... must read LEVEL)
    python analysis/qn_embedding/ablation_read.py draw [--out NAME]     figures from out/<NAME>.json
    python analysis/qn_embedding/ablation_read.py selftest
"""
import argparse, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "catalog_case")]

RUNS = {"qn": "catcase_v4_qn_large_s42", "no_BL": "qnabl_v4_no_BL_large_s42",
        "no_BL_spin": "qnabl_v4_no_BL_spin_large_s42", "pid": "catcase_v4_pid_large_s42",
        "species": "qnabl_v4_species_large_s42", "species_mass": "qnabl_v4_species_mass_large_s42"}
# one-entry-out arms (design 2026-12-14): each entry removed alone from the D630 table, against that table's arm
ENTRIES = {"no_Q": ("charge", "without $Q$", "vermillion"), "no_T3": ("weak isospin", "without $T_3$", "orange"),
           "no_colour": ("colour representation", "without colour", "purple"),
           "no_gen": ("generation", "without generation", "blue"), "no_mass": ("mass", "without mass", "sky")}
RUNS.update({a: f"qnabl_v4_no_BL_{a}_large_s42" for a in ENTRIES})
SETS = {"ablation": ["qn", "no_BL", "no_BL_spin", "pid", "species", "species_mass"],
        "entries": ["no_BL", "no_BL_spin", *ENTRIES]}
QN_SIDE, PID_SIDE = ("qn", "no_BL", "no_BL_spin"), ("pid", "species", "species_mass")
# figure names say what differs between the arms (CLAUDE.md); PDG-id arms open and dashed, as interp_read
ARMS = {"qn": {"label": "all quantum numbers", "color": "blue", "marker": "o", "zorder": 4},   # the control on top
        # of the arms that follow it (cold read 2026-12-14: hidden under them on the Delta histogram), under the truth
        "no_BL": {"label": "without $B$, $L$", "color": "sky", "marker": "^"},
        "no_BL_spin": {"label": "without $B$, $L$, spin", "color": "green", "marker": "v"},
        "pid": {"label": "PDG id, token", "color": "orange", "marker": "s", "open": True, "line": "--"},
        # each PDG-id arm its own dash, so one lying on another shows through its gaps (final cold read 2026-12-14:
        # "PDG id + mass, linear" invisible under the others on the Delta histogram)
        "species": {"label": "PDG id, linear", "color": "vermillion", "marker": "D", "open": True, "line": "-."},
        "species_mass": {"label": "PDG id + mass, linear", "color": "purple", "marker": "P", "open": True,
                         "line": ":", "lw": 2.0, "zorder": 3}}
for a, (_, lab, c) in ENTRIES.items():   # read against the D630 table arm (without B, L)
    ARMS[a] = {"label": lab, "color": c, "marker": "o"}
# (arm, reference): the design's comparisons; pid against qn reproduces interp_read.json's v4_D (a cross-check)
COMPARE = [("no_BL", "qn"), ("no_BL_spin", "qn"), ("species", "pid"), ("species_mass", "pid"),
           ("species_mass", "species"), ("pid", "qn")]
COMPARE += [(a, "no_BL") for a in ENTRIES] + [("no_BL_spin", "no_BL")]
# per set, the arm-against-control pairs that pick its example probes (the ablation set's as read at b615c79a7)
ARM_VS_CTRL = {"ablation": COMPARE[:4], "entries": [(a, "no_BL") for a in ENTRIES] + [("no_BL_spin", "no_BL")]}
ZS_EXTRA = [("H3", "external top at 172.5 GeV", ["H3"])]
# the box's x label: the median |ln ratio| as the Delta figures write it (Delta = ln ratio)
YL = r"$\mathrm{med}\,|\ln(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$"
TRAIN_GROUPS = [("train_pp", "training processes, $pp$"), ("train_ee", "training processes, $e^+e^-$")]
NBOOT = 10000


def zs_groups():
    """[(key, label, axes)] of the zero-shot groups: interp_read's six, then H3."""
    from interp_read import GROUPS
    return list(GROUPS) + ZS_EXTRA


def bands():
    """{group: band} (design 2026-12-13, seeds field)."""
    from interp_read import GROUPS, band
    sp = json.load(open(os.path.join(ROOT, "analysis/catalog_case/data/dan_on_v4_seed_spread.json")))
    b = {k: band(k, sp) for k, _, _ in GROUPS}
    b["H3"] = float(sp["v4"]["axes"]["H3"]["spread"])
    for k, _ in TRAIN_GROUPS:   # no measured spread of the training split: the hard regions' (trained processes)
        b[k] = b["hard"]
    return b


def train_class(name):
    """'train_ee', 'train_pp' or None (BSM training families) from a catalog_v4 training name v4_<initial>_<rest>."""
    ini = name.split("_")[1]
    return "train_ee" if ini == "epem" else None if ini in ("thdm", "zp") else "train_pp"


# ---------------------------------------------------------------- site side
def remote(runs_json, set_name="ablation"):
    """On CC: per arm and group {probe: [m, mse]}, the 3 picked probes' histograms; prints ABLREAD <json>."""
    import siteconf
    from interp_read import read_dir, group_probes
    from catcase_dist import probe_hists
    runs = json.loads(runs_json)
    reach = json.load(open(os.path.join(ROOT, "analysis/catalog_case/data/embed_reach.json")))
    twins = json.load(open(os.path.join(ROOT, "analysis/catalog_daniel/heldout_twins.json")))
    gp = group_probes(reach, twins)["v4"]
    dirs = {a: os.path.join(siteconf.SCRATCH, "zz_catcase_read_runs_" + r) for a, r in runs.items()}
    pp, missing = {}, {}
    for a, d in dirs.items():
        rd = read_dir(d)
        assert rd, f"{a}: no read in {d} (its catcase_read job has not run or wrote nothing)"
        mm = {p: [float(np.median(np.abs(q - t))), float(np.mean((q - t) ** 2))] for p, (t, q) in rd.items()}
        h3 = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(d, "H3", "*.npz"))}
        for k, _, _ in zs_groups():
            want = sorted(h3) if k == "H3" else gp[k]
            pp.setdefault(k, {})[a] = {p: mm[p] for p in want if p in mm}
            missing.setdefault(k, {})[a] = [p for p in want if p not in mm]
        z = np.load(os.path.join(siteconf.PROJECT_DIR, "runs", runs[a], "sigma_stage", "preds_test.npz"))
        r = np.log(np.abs(z["raw_pred"].ravel())) - np.log(np.abs(z["raw_truth"].ravel()))   # ln(pred/true)
        names, pid = [str(n) for n in z["names"]], z["process_id"].ravel()
        for i in np.unique(pid):
            k = train_class(names[i])
            if k:
                ri = r[pid == i]
                pp.setdefault(k, {}).setdefault(a, {})[names[i]] = [float(np.median(np.abs(ri))), float(np.mean(ri ** 2))]
    hist = {}
    for k, _, _ in zs_groups():
        picks = pick_probes(pp[k], ARM_VS_CTRL[set_name])
        hist[k] = [probe_hists(p, dirs, list(dirs)) for p in picks]
    out = {"runs": runs, "dirs": dirs, "per_probe": pp, "missing": missing, "hists": hist}
    json.dump(out, open(os.path.join(siteconf.SCRATCH, "ablation_read.json"), "w"))
    print("ABLREAD " + json.dumps(out))


def pick_probes(g, pairs):
    """The probes at the 16/50/84% quantiles of the mean over the set's arm-against-control `pairs` of log10 m ratio,
    among the probes every arm read."""
    arms = list(g)
    common = sorted(set.intersection(*(set(g[a]) for a in arms)))
    pairs = [(a, b) for a, b in pairs if a in g and b in g] or [(arms[0], arms[0])]
    if not common:
        return []
    s = {p: np.mean([np.log10(g[a][p][0] / g[b][p][0]) for a, b in pairs]) for p in common}
    o = sorted(common, key=lambda p: s[p])
    return list(dict.fromkeys(o[min(int(q * len(o)), len(o) - 1)] for q in (0.16, 0.5, 0.84)))


# ---------------------------------------------------------------- local side
def boot95(x, rng):
    i = rng.integers(0, len(x), (NBOOT, len(x)))
    return [float(v) for v in np.percentile(np.median(x[i], axis=1), [2.5, 97.5])]


def compare(g, a, b, w, rng, col=0):
    """D = median over the probes both read of log10(value_a/value_b), its bootstrap 95%, verdict at band w."""
    pr = sorted(set(g.get(a, {})) & set(g.get(b, {})))
    if not pr:
        return {"n": 0}
    x = np.array([np.log10(g[a][p][col] / g[b][p][col]) for p in pr])
    lo, hi = boot95(x, rng)
    v = "WORSE" if lo - w > 0 else "BETTER" if hi + w < 0 else "LEVEL"
    return {"n": len(pr), "D": float(np.median(x)), "ci95": [lo, hi], "band": w, "verdict": v}


def analyse(pp, rng=None):
    rng = rng or np.random.default_rng(42)
    B = bands()
    res = {}
    for k, g in pp.items():
        r = res[k] = {"band": B[k], "n": {a: len(v) for a, v in g.items()},
                      "median_m": {a: float(np.median([m for m, _ in v.values()])) for a, v in g.items() if v}}
        for a, b in COMPARE:
            if a in g and b in g:
                r[f"{a}/{b}"] = compare(g, a, b, B[k], rng)
                r[f"{a}/{b}_mse"] = compare(g, a, b, B[k], rng, col=1)   # beside only (D614)
        # best of each side: the arm of lowest median log10 m over the probes all arms of both sides read
        sides = [s for s in (QN_SIDE, PID_SIDE) if any(a in g for a in s)]
        if len(sides) == 2:
            common = sorted(set.intersection(*(set(g[a]) for s in sides for a in s if a in g)))
            best = [min((a for a in s if a in g), key=lambda a: np.median([np.log10(g[a][p][0]) for p in common]))
                    for s in sides]
            r["best"] = {"qn": best[0], "pid": best[1]}
            r["pid_best/qn_best"] = compare(g, best[1], best[0], B[k], rng)
    return res, decisions(res)


def decisions_entries(res):
    """The one-entry-out design's rule (2026-12-14): LEVEL on every group -> the entry goes; WORSE on any -> kept,
    naming the groups; BETTER somewhere and WORSE nowhere -> removed, the gain named."""
    arms = [a for a in [*ENTRIES, "no_BL_spin"] if any(f"{a}/no_BL" in r for r in res.values())]
    empty = {a: [k for k in res if not res[k].get(f"{a}/no_BL", {}).get("n")] for a in arms}
    if any(empty.values()):
        return {"NO DECISION": "groups without data: " + "; ".join(f"{a}: {', '.join(v)}" for a, v in empty.items() if v)}
    d = {}
    for a in arms:
        v = {k: res[k][f"{a}/no_BL"]["verdict"] for k in res}
        worse, better = [k for k, x in v.items() if x == "WORSE"], [k for k, x in v.items() if x == "BETTER"]
        lab = ENTRIES[a][0] if a in ENTRIES else "spin"
        d[a] = (f"{lab}: kept, WORSE on " + ", ".join(worse) if worse else
                f"{lab}: removed, BETTER on " + ", ".join(better) if better else
                f"{lab}: removed from the canonical encoding (LEVEL on every group)")
    return d


def decisions(res):
    """The design's outcome rules (2026-12-13); the one-entry-out set's in decisions_entries."""
    if not any("no_BL/qn" in r for r in res.values()) and any(f"{a}/no_BL" in r for r in res.values() for a in ENTRIES):
        return decisions_entries(res)
    d = {}
    # a decision only where every group holds the comparison (review 2026-12-13: a missing read read as LEVEL)
    empty = {c: [k for k in res if not res[k].get(c, {}).get("n")] for c in ("no_BL/qn", "no_BL_spin/qn",
                                                                           "species/pid", "pid_best/qn_best")}
    if any(empty.values()):
        return {"NO DECISION": "groups without data: " + "; ".join(f"{c}: {', '.join(v)}" for c, v in empty.items() if v)}
    for a, lab in (("no_BL", "B, L and the four zero columns"), ("no_BL_spin", "B, L, the zero columns and spin")):
        worse = [k for k in res if res[k].get(f"{a}/qn", {}).get("verdict") == "WORSE"]
        d[a] = (f"{lab}: removed from the canonical encoding (no group WORSE)" if not worse
                else f"{lab}: kept, WORSE on " + ", ".join(worse))
    e_off = [k for k in res if res[k].get("species/pid", {}).get("verdict") not in (None, "LEVEL")]
    # the species one-hot gives the 172.5 GeV top its own column (particle_ids.species_pdgs: trained tops are the
    # 50/300/600 GeV rows), never trained: on H3 the species arms read an unseen token, the token cell its trained 6
    # (D634: unseen particles only as BSM); said beside the design's rule, which counts H3
    e_sm = [k for k in e_off if k != "H3"]
    d["species_vs_token_note"] = ("H3 excluded (the species arms' 172.5 GeV top column is untrained): "
                                  + ("LEVEL on every other group" if not e_sm else "differs on " + ", ".join(e_sm)))
    d["species_vs_token"] = ("species one-hot through the property encoder reads as the token: LEVEL on every group"
                             if not e_off else "encoder path differs from the token on " + ", ".join(e_off)
                             + ": (f) is read against (e) only")
    v = {k: res[k].get("pid_best/qn_best", {}).get("verdict") for k in res}
    qn_b = [k for k, x in v.items() if x == "WORSE"]    # pID best worse = QN better
    pid_b = [k for k, x in v.items() if x == "BETTER"]
    d["qn_vs_pid"] = ("QN kept: better on " + ", ".join(qn_b) + ", worse on none" if qn_b and not pid_b else
                      "pIDs: better on " + ", ".join(pid_b) + ", worse on none" if pid_b and not qn_b else
                      "level on every group: pIDs, the simplest, unless the BSM test (D634) separates them"
                      if not qn_b and not pid_b else
                      "mixed (QN better on " + ", ".join(qn_b) + "; pIDs better on " + ", ".join(pid_b)
                      + "): the per-group figure to Joaquin, his call")
    return d


def bottom(recs, counts=True, keys=("truth", "pred")):
    """[bottom, None]: every bin drawn (0.5 for counts, half the smallest positive weighted bin); the top is fit_top's,
    the smallest that clears the legend and the process label (cold read 2026-12-14: a top at the cube of the data's
    range left 6 to 12 empty decades)."""
    v = [x for d in recs for k in keys for x in d[k] if x > 0]
    return [0.5 if counts else min(v) / 2, None]


def proc(pdg, r):
    """The process label: e+e- (mu+mu-) with the antilepton first, as the group names write it; the external-top
    group's label names the top mass it is read at."""
    from catcase_dist import tex
    p = list(pdg)
    if sorted(p[:2]) in ([-11, 11], [-13, 13]):
        p[:2] = sorted(p[:2])
    t = tex(p)
    return t + "\n$m_t = 172.5$ GeV" if r == "H3" else t


def draw(o, name):
    from tools.plot import draw as pdraw
    from interp_read import NAMES
    figs = os.path.join(HERE, "figs")
    os.makedirs(figs, exist_ok=True)
    pp = o["per_probe"]
    arms = [a for a in ARMS if any(a in g for g in pp.values())]
    lab = dict(NAMES, interp="relabellings of training processes", dan_new="new processes outside the training set",
               H3=r"external top at $m_t = 172.5$ GeV", **dict(TRAIN_GROUPS))
    lab["hard"] = r"$\sqrt{\hat s}\in[6,20]$ TeV, $p_T\geq30$ GeV"   # sqrt(s_hat) in TeV as its axes; masses and p_T in GeV
    lab = {k: v.replace("\n", " ") for k, v in lab.items()}
    keys = [k for k in pp if all(pp[k].get(a) for a in arms)]
    order = sorted(keys, key=lambda k: np.median([m for m, _ in pp[k]["qn"].values()]))   # best to worst
    common = {k: sorted(set.intersection(*(set(pp[k][a]) for a in arms))) for k in order}
    recs = [{"arm": a, "group": i, "y": pp[k][a][p][0]} for i, k in enumerate(order) for a in arms for p in common[k]]
    pdraw({"kind": "box", "out": f"{figs}/{name}_box", "records": recs, "arms": {a: ARMS[a] for a in arms},
           "groups": [lab[k] for k in order], "xscale": "log", "xlabel": YL, "legend": "upper right", "row_in": 0.7,
           "legend_pt": "min", "legend_title": "filled: quantum numbers, hollow: PDG id"})
    for k, hs in o.get("hists", {}).items():
        for j, r in enumerate(hs):
            st = {a: ARMS[a] for a in arms}
            base = f"{figs}/{name}_%s_{k}_{j}"
            pl = proc(r["pdg"], k)
            pdraw({"kind": "delta", "out": base % "delta", "records": r["delta"], "arms": st,
                   "legend_title": pl, "legend_cell": True, "legend": "upper left", "fit_top": True,
                   "ylim": bottom(r["delta"], keys=("counts",))})
            # log ratio axes with round ticks: a 2x deviation of a good arm reads beside a 1e5 one; the legend in its own box
            # beside the plot, so each y range is its data's (cold read 2026-12-14: 3 to 4 empty decades over the legend)
            pdraw({"kind": "truepred", "out": base % "lm2", "records": r["lm2"], "arms": st, "log_ratio": True, "pow_ticks": True,
                   "xlabel": r"$\log_{10}|\mathcal{M}|^2$", "ylabel": "events per bin", "ratio_label": r"$N_{\rm pred}/N_{\rm true}$",
                   "legend_title": pl, "legend_cell": True, "fit_top": True, "ylim": bottom(r["lm2"])})
            # sqrt(s_hat) in TeV, the box's unit for the hard regions (cold read 2026-12-14: TeV there, GeV here)
            sh = [dict(d, edges=[x / 1e3 for x in d["edges"]]) for d in r["shat"]]
            pdraw({"kind": "truepred", "out": base % "shat", "records": sh, "arms": st, "log_ratio": True, "pow_ticks": True,
                   "xlabel": r"$\sqrt{\hat s}$ [TeV]", "ylabel": r"$S=\sum_{\rm bin}|\mathcal{M}|^2$",
                   "ratio_label": r"$S_{\rm pred}/S_{\rm true}$", "legend_title": pl, "legend_cell": True, "fit_top": True,
                   "ylim": bottom(sh, counts=False)})


def report(res, dec):
    for k, r in res.items():
        for c in [c for c in r if "/" in c and not c.endswith("_mse")]:
            x = r[c]
            if x.get("n"):
                print(f"{k:9s} {c:24s} n={x['n']:3d} D={x['D']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"
                      f" band {x['band']:.3f}: {x['verdict']}  (MSE D {r[c + '_mse']['D']:+.3f})"
                      if c + "_mse" in r else f"{k:9s} {c:24s} n={x['n']:3d} D={x['D']:+.3f}: {x['verdict']}")
    for k, v in dec.items():
        print(f"DECISION {k}: {v}")


def selftest():
    """An arm against itself reads D = 0, LEVEL; an arm 2x worse on one group reads WORSE there only; the
    outcome rules on synthetic verdicts."""
    rng = np.random.default_rng(0)
    gk = [k for k, _, _ in zs_groups()] + [k for k, _ in TRAIN_GROUPS]
    base = {k: {f"{k}_{i}": float(np.exp(rng.normal(-2, 0.5))) for i in range(30)} for k in gk}
    pp = {}
    for k in gk:
        pp[k] = {}
        for a in ARMS:
            f = 2.0 if (a == "no_BL_spin" and k == "legs") else 1.0
            pp[k][a] = {p: [m * f * (1 if a in ("qn", "no_BL") else np.exp(rng.normal(0, 0.01))), m * m]
                        for p, m in base[k].items()}
    res, dec = analyse(pp, rng)
    assert all(res[k]["no_BL/qn"]["D"] == 0 and res[k]["no_BL/qn"]["verdict"] == "LEVEL" for k in gk)
    assert res["legs"]["no_BL_spin/qn"]["verdict"] == "WORSE"
    assert all(res[k]["no_BL_spin/qn"]["verdict"] == "LEVEL" for k in gk if k != "legs")
    assert dec["no_BL"].endswith("(no group WORSE)") and dec["no_BL_spin"].endswith("WORSE on legs"), dec
    assert dec["qn_vs_pid"].startswith("level on every group"), dec
    del pp["legs"]["no_BL"]   # an arm with no read on a group: no decision, the group named
    assert list(analyse(pp, rng)[1]) == ["NO DECISION"] and "legs" in analyse(pp, rng)[1]["NO DECISION"]
    assert pick_probes(pp["legs"], ARM_VS_CTRL["ablation"]) and len(pick_probes(pp["legs"], ARM_VS_CTRL["ablation"])) <= 3
    # the ablation set's example probes are the ones its read drew (out/ablation_read.json @b615c79a7)
    o = json.load(open(os.path.join(HERE, "out", "ablation_read.json")))
    for k, h in o["hists"].items():
        assert pick_probes(o["per_probe"][k], ARM_VS_CTRL["ablation"]) == [x["probe"] for x in h], k
    assert train_class("v4_epem_mumu") == "train_ee" and train_class("v4_bbx_aggg") == "train_pp" \
        and train_class("v4_zp_x") is None
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "draw", "selftest", "remote"])
    ap.add_argument("--as", dest="alias", action="append", default=[], metavar="ARM=RUN")
    ap.add_argument("--out", default=None, help="default ablation_read, entries_read for --set entries")
    ap.add_argument("--set", default="ablation", choices=list(SETS), help="the arms read (entries: one-entry-out)")
    ap.add_argument("--runs", help="remote: the arm -> run map as JSON")
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "remote":
        return remote(a.runs, a.set)
    a.out = a.out or {"ablation": "ablation_read", "entries": "entries_read"}[a.set]
    path = os.path.join(HERE, "out", a.out + ".json")
    if a.cmd == "read":
        from analysis.common.readers import site_python
        runs = dict({k: RUNS[k] for k in SETS[a.set]}, **dict(kv.split("=", 1) for kv in a.alias))
        src = ("import sys; sys.path.insert(0, 'analysis/qn_embedding'); import ablation_read as A; "
               "A.remote(sys.argv[1], sys.argv[2])")
        o = site_python(src, ["'" + json.dumps(runs) + "'", a.set], "ABLREAD", timeout=600, job_timeout=3600)
        o["result"], o["decisions"] = analyse(o["per_probe"])
        json.dump(o, open(path, "w"), indent=0)
        print("->", path)
    o = json.load(open(path))
    report(o["result"], o["decisions"])
    draw(o, a.out)


if __name__ == "__main__":
    main()
