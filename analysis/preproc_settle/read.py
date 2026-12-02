"""The preprocessing test's per-axis read under its win rule (plan entry preproc_settle, design 2026-11-29T19:52 outcome),
from the committed collects in data/. Per read (a process's region, a Z+ng n, a catalog axis) each arm's median
|ln(|M|^2_pred/|M|^2_true)|; X beats Y when Y's over X's exceeds the read's bar (measured seed spread), loses when X's over
Y's does, level otherwise. A run failing the curve test (tools/kit_curves.py read: separation, end_up) is flagged and its
wins are not counted, nor the losses of another arm to it. An axis is won by X against Y when X beats Y on two reads of it and loses on none.

    python analysis/preproc_settle/read.py            -> data/read.json and a printed table
"""
import json, re
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
KIT_CORE, KIT_DEEP, ZNG = 1.23, 3.35, 1.51          # kit_zoom_spread.json, d539s.json (design sources)
CONTROLS = ("A0", "A1")


def J(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else None


def curve_flags():
    well = {}
    for f in ("kit_curves_pre_lxplus_read.json", "kit_curves_pre_read.json", "kit_curves_pre_a7_read.json"):   # later files override
        for r in (J(f) or {"rows": []})["rows"]:
            well[r["run"]] = r["well"]
    # the KIT catalogue fine-tunes: the like-for-like curve test (tools/kit_curves.py rawread, step 13: validation against
    # the training-event loss at the same EMA weights, no L2), replacing the per-batch training median of the files above
    for f in ("kit_curves_raw_catft_read.json", "kit_curves_raw_catft_lxplus_read.json", "kit_curves_raw_catft_a7_read.json",
              "kit_curves_raw_catft_a2_read.json", "kit_curves_raw_zngft_cc_read.json",
              "kit_curves_raw_zngft_lxplus_read.json",
              "kit_curves_raw_ttloop_read.json"):   # and the Z+ng and t tbar one-loop fine-tunes and controls (settled gap)
        for run, q in (J(f) or {"rows": {}})["rows"].items():
            well[run] = q["well"]
    return well


def kit_reads(zoom_files, runs_files, label_of, axis, well):
    """core and each family's deepest band bin (kit_zoom.spread's definition) per process"""
    out = []
    for zf, rf in zip(zoom_files, runs_files):
        z, runs = J(zf), J(rf)
        if z is None:
            continue
        for p, o in z.items():
            core, deep = {}, defaultdict(dict)
            for lab, rows in o["core"]["arms"].items():
                arm = label_of(lab)
                if arm is None:
                    continue
                run = os.path.basename(runs[p][lab][0])
                core[arm] = (rows[0]["lnmed"], well.get(run))
                for fam, F in o["fams"].items():
                    deep[fam][arm] = (F.get("band", F["all"])["arms"][lab][0]["lnmed"][0], well.get(run))
            out.append(dict(axis=axis[0], read=f"{p} bulk core", bar=KIT_CORE, arms=core))
            out += [dict(axis=axis[1], read=f"{p} deepest {fam}", bar=KIT_DEEP, arms=a) for fam, a in deep.items()]
    return out


def merge_reads(reads):
    m = {}
    for r in reads:
        k = (r["axis"], r["read"])
        if k in m:
            m[k]["arms"].update(r["arms"])
        else:
            m[k] = r
    return list(m.values())


def main():
    well = curve_flags()
    R = []
    # training region and phase space from scratch: KIT u ubar g, u ubar g g at 1e5
    R += merge_reads(kit_reads(["kit_parents_zoom_cc.json", "kit_parents_zoom_lxplus.json"],
                               ["kit_parents_runs_cc.json", "kit_parents_runs_lxplus.json"],
                               lambda l: l.split()[0] if l.endswith(" n100000") else None,
                               ("training region", "phase space, from scratch"), well))
    # phase space fine-tuned from each arm's catalog parent (the bulk core of the fine-tunes goes beside)
    R += merge_reads(kit_reads(["catft_zoom_cc.json", "catft_zoom_lxplus.json"],
                               ["catft_runs_cc.json", "catft_runs_lxplus.json"],
                               lambda l: l.split()[1], ("phase space, fine-tuned (bulk core)", "phase space, fine-tuned"),
                               well))
    # loops: t tbar one-loop fine-tunes (and their from-scratch controls beside)
    tt, ttr = J("ttloop_zoom.json"), J("ttloop_runs.json")
    for d in ("d1000", "d10000"):
        for mode, ax in (("ft", "loops, fine-tuned"), ("scr", "loops, from scratch (control)")):
            arms = {}
            for lab, rows in tt["ee_tt_virt_finite"]["core"]["arms"].items():
                m, arm, dd = lab.split()
                if m == mode and dd == d:
                    run = os.path.basename(ttr["ee_tt_virt_finite"][lab][0])
                    arms[arm] = (rows[0]["lnmed"], well.get(run))
            R.append(dict(axis=ax, read=f"t tbar one-loop bulk core D_ft {d[1:]}", bar=KIT_CORE, arms=arms))
    # catalog zero-shot axes (H2, H2.5 legs; H5 loops), bars from the A1 seed-43 / seed-44 twin
    zs = {}
    for f in ("score_zs_pre6.json", "score_zs_pre_a6l1.json", "score_zs_pre_l3s44.json", "score_zs_pre_a7.json", "score_zs_pre_a2.json"):
        zs.update((J(f) or {"agg": {}})["agg"])
    if "A1s44" in zs:
        for axn, ax, m in (("H2", "legs, zero-shot", "lnmed"), ("H2p5", "legs, zero-shot", "lnmed"),
                           ("H5", "loops, zero-shot", "lnmed_all")):
            v = {a: (zs[a][axn]["axis"][m], None) for a in zs if axn in zs[a]}
            bar = max(v["A1"][0], v["A1s44"][0]) / min(v["A1"][0], v["A1s44"][0])
            v.pop("A1s44")
            R.append(dict(axis=ax, read=f"catalog {axn} zero-shot ({m}, median over classes)", bar=bar, arms=v))
    # catalog H5 fine-tuned, median over classes; bar from the seed-44 twin when scored
    h5 = {}
    for f in ("score_ft_h5_pre9.json", "score_ft_h5_l3s44.json", "score_ft_h5_r3.json", "score_ft_h5_a7.json", "score_ft_h5_a2.json"):   # r3: A4/A6 reruns (10b)
        h5.update((J(f) or {"agg": {}})["agg"])
    import numpy as np
    for d in ("d1000", "d10000"):
        for mode, ax in (("ft", "loops, fine-tuned"), ("scr", "loops, from scratch (control)")):
            v = {k.split("_")[1].upper().replace("A5A", "A5a").replace("A5B", "A5b").replace("A5C", "A5c"):
                 (float(np.median([c["lnmed"] for c in cl.values()])), None)
                 for k, cl in h5.items() if k.startswith(f"h5{mode}_") and k.endswith("_" + d) and "seed44" not in k}
            # the twin is fine-tuned only: its fine-tune spread is the bar of both the fine-tunes and the controls
            tw, a1 = h5.get(f"h5ft_a1_seed44_{d}"), h5.get(f"h5ft_a1_{d}")
            bar = None
            if tw and a1:
                t, u = (float(np.median([c["lnmed"] for c in x.values()])) for x in (tw, a1))
                bar = max(t, u) / min(t, u)
            R.append(dict(axis=ax, read=f"catalog H5 D_ft {d[1:]} per class (median over 28 classes)", bar=bar, arms=v))
    # legs: Z+ng n=4 zero-shot from the n<=3 joint parents, raw and affine-mapped
    z = J("zng_joint_benchmark.json")["runs"]
    for kind in ("", " affine-mapped"):
        v = {}
        for k, r in z.items():
            if k.startswith("joint pre_zng3_") and k.endswith(f"{kind}|4") and (kind or "affine" not in k):
                arm = k.split("pre_zng3_")[1].split("_")[0]
                v[arm] = (r["median_abs_ln"], well.get(f"kit_A_uq_zg_me2_n500000_t200000_pre_zng3_{arm}_seed43"))
        R.append(dict(axis="legs, zero-shot", read=f"Z+4g zero-shot from n<=3{kind or ' raw'}", bar=ZNG, arms=v))
    # legs fine-tuned: Z+4g from the n<=3 parents and the from-scratch controls (benchmark.py collect, pre <tag>)
    zf = J("zng_ft_benchmark_r3.json")   # r3: A4/A6 reruns (10b); collect keeps the latest _rN
    if zf:
        for d in ("d1000", "d10000"):
            for mode, ax in (("zngft3", "legs, fine-tuned"), ("zngscr3", "legs, from scratch (control)")):
                v = {}
                for k, r in zf["runs"].items():
                    m = re.match(rf"pre {mode}_([A-Z0-9a-z]+)_{d}(_r\d+)?\|4$", k)   # collect keeps the latest rerun
                    if m:
                        arm = m.group(1)
                        v[arm] = (r["median_abs_ln"], well.get(os.path.basename(r["run"])))
                R.append(dict(axis=ax, read=f"Z+4g D_ft {d[1:]}", bar=ZNG, arms=v))
    # verdicts
    for r in R:
        r["vs"] = {}
        if r["bar"] is None:
            continue
        for x, (vx, wx) in r["arms"].items():
            for y in CONTROLS:
                if y == x or y not in r["arms"]:
                    continue
                vy, wy = r["arms"][y]
                res = "win" if vy / vx > r["bar"] else "loss" if vx / vy > r["bar"] else "level"
                if res == "win" and wx is False:
                    res = "win (curve test failed, not counted)"
                if res == "loss" and wy is False:   # X's loss is Y's win: not counted when Y fails the curve test
                    res = "loss (control's curve test failed, not counted)"
                r["vs"].setdefault(x, {})[y] = res
    axes = defaultdict(lambda: defaultdict(lambda: {"win": 0, "loss": 0, "level": 0}))
    for r in R:
        for x, d in r["vs"].items():
            for y, res in d.items():
                axes[(r["axis"], y)][x][res if res in ("win", "loss") else "level"] += 1   # uncounted win or loss: level
    summary = {f"{ax} vs {y}": {x: dict(c, won=c["win"] >= 2 and c["loss"] == 0) for x, c in v.items()}
               for (ax, y), v in axes.items()}
    json.dump({"reads": R, "axes": summary}, open(os.path.join(D, "read.json"), "w"), indent=1)
    for r in R:
        bar = f"{r['bar']:.2f}" if r["bar"] else "n/a"
        print(f"\n[{r['axis']}] {r['read']}  bar {bar}")
        for x, (v, w) in sorted(r["arms"].items(), key=lambda t: t[1][0]):
            flag = "" if w is None else ("" if w else "  CURVE FAIL")
            print(f"  {x:5s} {v:.3e}{flag}  " + " ".join(f"vs {y}: {res}" for y, res in r["vs"].get(x, {}).items()))
    print("\nAXES (won = >= 2 wins, no loss)")
    for k, v in summary.items():
        print(k, {x: (c["win"], c["loss"], c["level"], "WON" if c["won"] else "") for x, c in v.items()})


if __name__ == "__main__":
    main()
