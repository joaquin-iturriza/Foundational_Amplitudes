"""loop_transfer_uudd step 42 (a): a from-scratch run at its parent's seed starts from the parent's own first weights (ft_edge, 2026-12-23).
Which runs here do, and does any fine-tuned/from-scratch comparison change its verdict without that from-scratch seed?

    python3 analysis/loop_transfer_uudd/seed_overlap.py probe    # weights on CC-IN2P3 -> data/seed_overlap_weights.json (a CPU job: call again to read)
    python3 analysis/loop_transfer_uudd/seed_overlap.py read     # -> data/seed_overlap.json
    python3 analysis/loop_transfer_uudd/seed_overlap.py claims

probe: the cosine between the parent's trained block matrices and a run's, at the run's first kept checkpoint (step 1, else its best). It is 0 within
1/sqrt(number of weights) for two independent starts. read: every comparison as stated (all seeds of both cells) and with the from-scratch cell's shared
seed left out, by the band rule each comparison was stated with; the fine-tuned cell keeps its three seeds. Two seeds' median is their mean."""
import json, os, sys

import numpy as np

import uuddg_read as U   # before edge_read: it names transfer_read's family
import edge_read as E

W_OUT, OUT = (os.path.join(E.DATA, f) for f in ("seed_overlap_weights.json", "seed_overlap.json"))
SEEDS = E.SEEDS
EEDDG = "$2\\to2$ + $e^+e^-\\to d\\bar dg$,\n"
ARMS8 = {"ftLvbpropsrch": "$2\\to2$", "ftLoff42vbfix": "$2\\to2$, retrained\nat seed 42", "ftLoff43vbfix": "$2\\to2$, retrained\nat seed 43",
         "ftLddgvbfix": EEDDG + "50k", "ftLddgrandvbfix": EEDDG + "30k random", "ftLddghardvbfix": EEDDG + "30k, $y\\geq0.05$",
         "ftLddgrand10kvbfix": EEDDG + "10.5k random", "ftLddgsoftvbfix": EEDDG + "10.5k, $y<0.05$"}   # par:uuddg-none's pretrained arms: their parents' data, the panel labels
FRESH = ("S", "SP", "SatF", "Sinp", "SPT", "Sb2")   # arms that build their network from the run's own seed (NatS: seed + 1, _shrink_perturb)
PARENT_SEED = 42   # source: the parents' config.yaml (probe reads it); retrained at 43: the parents of ftLoff43vbfix and of the ftT_T43 control
PRE = "runs/ltu_pre_"

REMOTE = r'''
import glob, gzip, io, json, os, sys
import numpy as np, torch, yaml
def load(rd):
    fs = [f for p in ("step1", "best") for f in sorted(glob.glob(os.path.join(rd, "models", "model_run0_" + p + ".pt*")))]
    if rd.startswith("runs/ltu_pre_"): fs = [f for f in fs if "_best" in f]
    if not fs: return None
    b = open(fs[0], "rb").read()
    c = torch.load(io.BytesIO(gzip.decompress(b) if fs[0].endswith(".gz") else b), map_location="cpu", weights_only=False)
    sd = c.get("model_live", c["model"]) if "step1" in fs[0] or rd.startswith("runs/ltu_pre_") else c["model"]
    cfg = yaml.safe_load(open(os.path.join(rd, "config.yaml")))
    w = {k[k.index("blocks."):]: v.double().reshape(-1) for k, v in sd.items() if v.ndim == 2 and "blocks." in k}
    if not w: raise SystemExit("no block matrix in " + fs[0] + ": " + " ".join(list(sd)[:12]))
    return {"seed": cfg["seed"], "file": os.path.basename(fs[0]), "in": {k: list(v.shape) for k, v in sd.items() if "linear_in" in k and v.ndim > 1 and "blocks." not in k}, "w": w}
got = {rd: load(rd) for rd in sys.argv[1:]}
P = {k: v for k, v in got.items() if v and k.startswith("runs/ltu_pre_")}
out = {}
for rd, r in got.items():
    if not r: out[rd] = None; continue
    o = out[rd] = {"seed": r["seed"], "file": r["file"], "in": r["in"], "cos": {}}
    x = torch.cat([r["w"][k] for k in sorted(r["w"])]); o["n"] = x.numel()
    for p, q in P.items():
        if p != rd and {k: v.numel() for k, v in q["w"].items()} == {k: v.numel() for k, v in r["w"].items()}:
            y = torch.cat([q["w"][k] for k in sorted(q["w"])]); o["cos"][p] = float(x @ y / x.norm() / y.norm())
print("SEEDOVL " + json.dumps(out))
'''


def probe():
    from common.readers import site_python
    runs = [r["run_dir"] for r in E.live().values() if r["site"] == "ccin2p3" and r["arm"] in FRESH + ("NatS",)]
    for f in ("transfer_read_shstd.json", "transfer_read_maitre.json"):   # the 2->2 targets' from-scratch cells
        for c, v in json.load(open(os.path.join(E.DATA, f)))["cells"].items():
            if c.split("/")[1] in ("scr", "scrvb") and c.endswith(("/d4", "/d6")):
                runs += ["runs/" + t.replace("__", "/") for t in v["runs"].values()]
    pre = [f"{PRE}{p}/trial_0000" for p in ("vb_L22", "vb_L22ddg", "vb_L22ddghard", "vb_L22ddgrand", "vb_L22uuddgtree", "shstd_T", "shstd_TL1",
                                            "shstd_TL2", "shstd_TL3", "vb_TL1", "vb_TL2", "vb_TL3", "maitre_T", "maitre_TL1", "maitre_TL3")] + [
        PRE + "shstd_T/trial_0001_r1", PRE + "vb_L22tf32off_s43/trial_0000"]
    got = site_python(REMOTE, pre + sorted(set(runs)), "SEEDOVL", job_timeout=1800)
    json.dump(got, open(W_OUT, "w"), indent=1)
    weights()


def weights():
    got = json.load(open(W_OUT))
    print("not read:", [k for k, v in got.items() if v is None])
    for p in (k for k, v in got.items() if v and k.startswith(PRE)):
        g = {}
        for k, v in got.items():
            if v and not k.startswith(PRE) and p in v["cos"]:
                fam = "NatS" if "_edge_ft_" in k else "fresh"
                g.setdefault((fam, v["file"].split("run0_")[1].split(".")[0], v["seed"]), []).append(v["cos"][p])
        print(p, "seed", got[p]["seed"], "in", got[p]["in"], {" ".join(map(str, k)): f"{min(v):.3f}..{max(v):.3f} (n={len(v)})" for k, v in sorted(g.items())})


def verdict(a, b, floor):
    a, b = np.asarray(a), np.asarray(b)
    s, q = max(a.max() / a.min(), b.max() / b.min(), floor), float(np.median(a) / np.median(b))
    return {"ratio": q, "band": float(s), "verdict": "above" if q > s else "below" if q < 1 / s else "within"}


def both(num, den, fresh_num, fresh_den, floor, drop=PARENT_SEED):
    """{all, without, control}: the ratio of two {seed: value} cells with every seed; with the parent's seed `drop` left out of the cells that start from
    their own seed; and the same with each other seed left out instead, which costs the band as much and removes no shared start."""
    cut = lambda c, f, d: [v for s, v in c.items() if not (f and s == d)]
    v = lambda d: verdict(cut(num, fresh_num, d), cut(den, fresh_den, d), floor)
    return {"all": v(None), "without": v(drop), "control": [v(s) for s in SEEDS if s != drop]}


def read():
    out = {"edge": {}, "b2": {}, "earlier": {}, "two_to_two": {}, "refit": {}}
    per = json.load(open(E.OUT))["runs"]
    for D in (4, 6):   # par:uuddg-edge
        for g in ("all", "mse", "hard", "coll", "soft"):
            c = lambda a: {s: per[f"d{D}_{a}_s{s}"][g] for s in SEEDS}
            for n, (a, b) in E.PAIRS.items():
                if a in FRESH or b in FRESH:
                    out["edge"][f"d{D} {n} {g}"] = both(c(a), c(b), a in FRESH, b in FRESH, E.FLOOR)
    B = json.load(open(E.B2_OUT))
    for n, gs in B["pairs"].items():   # par:uuddg-pt and the fixed-batch arms
        D, ab = n.split(" "); a, b = ab.split("/")
        for g in gs:
            c = lambda x: {int(s): v for s, v in B["cells"][f"{D}_{x}"][g]["seeds"].items()}
            if a in FRESH or b in FRESH:
                out["b2"][f"{n} {g}"] = both(c(a), c(b), a in FRESH, b in FRESH, E.FLOOR)
    for k in (5, 7, 8):   # the fixed batch's fine-tune over from scratch at the sizes edge_read.read_b2 does not pair
        c = lambda x: {int(s): v for s, v in B["cells"][f"d{k}_{x}"]["all"]["seeds"].items()}
        out["b2"][f"d{k} Fb2/Sb2 all"] = both(c("Fb2"), c("Sb2"), False, True, E.FLOOR)
    z = U.load()
    for k in U.KS:   # par:uuddg-none (from scratch over each pretrained arm), sec:uuddg-mse; their rule has no floor
        s = U.seed_errors(z, "scrvbpropsrch", k)
        for a in ARMS8:
            out["earlier"][f"d{k} scr/{a}"] = both(s, U.seed_errors(z, a, k), True, False, 1.0, drop=43 if a == "ftLoff43vbfix" else PARENT_SEED)
        for sc, ft in (("scrvbsrch", "ftLvbsrch"), ("scrvbmsesrch", "ftLvbmsesrch")):
            if f"{ft}/d{k}" in json.load(open(U.OUT))["cells"]:
                out["earlier"][f"d{k} {sc}/{ft}"] = both(U.seed_errors(z, sc, k), U.seed_errors(z, ft, k), True, False, 1.0)
    two, tuned = {}, {}
    spread = json.load(open(os.path.join(E.ROOT, "analysis", "transfer", "relmeasure_cells.json")))["search_spread"]   # transfer_read.read's band floor
    for fam in ("shstd", "maitre"):   # the 2->2 targets
        z2 = np.load(os.path.join(E.DATA, f"transfer_read_{fam}.npz"))
        C = json.load(open(os.path.join(E.DATA, f"transfer_read_{fam}.json")))["cells"]
        def err(c):
            m = {int(s): float(np.median(np.abs(np.log(np.abs(z2[f"{t}/vp"]) / np.abs(z2[f"{t}/vt"]))))) for s, t in C[c]["runs"].items() if f"{t}/vp" in z2.files}
            assert np.isclose(np.median(list(m.values())), C[c]["med_abs_ln"]["median"], rtol=1e-6), (c, m, C[c]["med_abs_ln"])
            return m
        for c in C:
            p, a, k = c.split("/")
            if not isinstance(C[c], dict):   # the parent-retraining floor, a number
                continue
            if C[c]["med_abs_ln"]["n"] == 3 and not a.endswith("_T43"):
                (two if a in ("scr", "scrvb") else tuned)[f"{fam} {c}"] = err(c)
            if a.startswith("ft") and not a.endswith("_T43"):   # transfer_read states no comparison of the parent retrained at 43
                for sc in ("scr", "scrvb"):
                    if f"{p}/{sc}/{k}" in C and C[f"{p}/{sc}/{k}"]["med_abs_ln"]["n"] == 3 == C[c]["med_abs_ln"]["n"]:
                        out["two_to_two"][f"{fam} {p} {k} {a}/{sc}"] = both(err(c), err(f"{p}/{sc}/{k}"), False, True, spread[k])
    # is the shared start itself better or worse? each from-scratch cell's error at the parent's seed over the geometric mean of its two others
    cells = {f"edge d{D}_{a}": {s: per[f"d{D}_{a}_s{s}"]["all"] for s in SEEDS} for D in (4, 6) for a in ("S", "SP", "SatF")}
    cells.update({f"b2 {c}": {int(s): v for s, v in B["cells"][c]["all"]["seeds"].items()} for c in B["cells"] if c.split("_")[1] in FRESH})
    cells.update({f"earlier d{k} {a}": U.seed_errors(z, a, k) for k in U.KS for a in ("scrvbpropsrch", "scrvbsrch", "scrvbmsesrch") if f"{a}/d{k}" in json.load(open(U.OUT))["cells"]})
    cells.update(two)
    # the same on fine-tuned cells: in a searched cell seed 42 is the search's best trial and 43, 44 its reruns, so it reads low there without any shared start
    tuned.update({f"earlier d{k} {a}": U.seed_errors(z, a, k) for k in U.KS for a in ("ftLvbpropsrch", "ftLvbsrch", "ftLvbmsesrch") if f"{a}/d{k}" in json.load(open(U.OUT))["cells"]})
    tuned.update({f"edge d{D}_{a}": {s: per[f"d{D}_{a}_s{s}"]["all"] for s in SEEDS} for D in (4, 6) for a in ("NatS", "FatS", "F")})
    tuned.update({f"b2 {c}": {int(s): v for s, v in B["cells"][c]["all"]["seeds"].items()} for c in B["cells"] if c.split("_")[1] in ("PT", "Fb2", "noLD")})
    for name, cs in (("scratch_cells", cells), ("tuned_cells", tuned)):
        out[name] = {c: {**{str(s): v for s, v in e.items()}, "ln_42": float(np.log(e[42]) - (np.log(e[43]) + np.log(e[44])) / 2)} for c, e in cs.items()}
    # the trunk refits (validation median |ln|): the parent's frozen trunk against a fresh one, with and without the parent's own first weights
    Q, R = json.load(open(os.path.join(E.DATA, "edge_trajsum.json"))), json.load(open(E.PT_REFIT))
    for D in (4, 6):
        out["refit"][f"d{D}"] = {"S": dict(zip(map(str, SEEDS), Q[f"d{D}"]["refit0"]["S"])), "F": dict(zip(map(str, SEEDS), Q[f"d{D}"]["refit0"]["F"])),
                                 **{a: {str(s): R[f"d{D}_{a}_s{s}"]["step0"]["refit"] for s in SEEDS} for a in ("Sb2", "Fb2CC", "PT")}}
    json.dump(out, open(OUT, "w"), indent=1)
    show(out)


def seed42(out, name):
    """by how seed 42 was made: the search's own best trial (43, 44 its reruns), or a rerun like the other two"""
    g = {"searched": ("earlier", "shstd", "maitre"), "rerun": ("edge", "b2")}
    x = {k: np.array([v["ln_42"] for c, v in out[name].items() if c.startswith(p)]) for k, p in g.items()}
    return {k: (float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5), len(v)) for k, v in x.items()}


def show(out=None):
    out = out or json.load(open(OUT))
    for grp in ("edge", "b2", "earlier", "two_to_two"):
        ch = {n: v for n, v in out[grp].items() if v["all"]["verdict"] != v["without"]["verdict"]}
        side = lambda v, w: (v["all"]["ratio"] - 1) * (w["ratio"] - 1) < 0
        rev = [n for n, v in out[grp].items() if side(v, v["without"])]
        ctl = [[sum(v["control"][i]["verdict"] != v["all"]["verdict"] for v in out[grp].values()), sum(side(v, v["control"][i]) for v in out[grp].values())] for i in (0, 1)]
        opp = [n for n, v in out[grp].items() if {v["all"]["verdict"], v["without"]["verdict"]} == {"above", "below"}]
        print(f"{grp}: {len(out[grp])} comparisons, {len(ch)} change verdict, {len(rev)} change side of 1; leaving out each other seed instead: {ctl}; reversed {opp}")
        for n, v in ch.items():
            print("  VERDICT", n, *(f"{k} {x['ratio']:.3g} (band {x['band']:.3g}) {x['verdict']}" for k, x in v.items() if k != "control"))
        for n in rev:
            v = out[grp][n]
            if n.endswith(" all") or grp in ("earlier", "two_to_two"):
                print("  SIDE", n, *(f"{k} {x['ratio']:.3g} (band {x['band']:.3g})" for k, x in v.items() if k != "control"))
    for name in ("scratch_cells", "tuned_cells"):
        print("ln(error at seed 42 / geometric mean of seeds 43 and 44), mean +- standard error (cells):", name, {k: f"{m:.3f} +- {e:.3f} ({n})" for k, (m, e, n) in seed42(out, name).items()})
    print("refit at step 0:", json.dumps(out["refit"]))


def moved(grp, which):
    return sum(v["all"]["verdict"] != which(v)["verdict"] for v in grp.values())


def claims():
    """One JSON line for docs/results.tex: <D>.<pair>[_mse] without the shared seed, its band, and the verdict counts."""
    J, f, out = json.load(open(OUT)), lambda x: float(f"{x:.3g}"), {}
    for grp in ("edge", "b2"):
        for n, v in J[grp].items():
            D, ab, g = n.split(" ")
            if g in ("all", "mse"):
                o, k = out.setdefault(D, {}), ab + ("_mse" if g == "mse" else "")
                o[k], o[k + "_band"] = f(v["without"]["ratio"]), f(v["without"]["band"])
    for n, v in J["earlier"].items():
        D, ab = n.split(" ")
        o = out.setdefault(D, {})
        o[ab], o[ab + "_band"] = f(v["without"]["ratio"]), f(v["without"]["band"])
    for grp in ("edge", "b2", "earlier", "two_to_two"):
        out[grp] = {"n": len(J[grp]), "changed": moved(J[grp], lambda v: v["without"]), "control": [moved(J[grp], lambda v: v["control"][i]) for i in (0, 1)]}
    m, b = J["earlier"]["d5 scrvbmsesrch/ftLvbmsesrch"]["all"], J["b2"]["d8 Fb2/Sb2 all"]["all"]   # two readings as stated, with all seeds
    out["d5"].update(mse_all=f(m["ratio"]), mse_all_band=f(m["band"]))
    out["d8"].update(fixed_all=f(b["ratio"]), fixed_all_band=f(b["band"]))
    for D in ("d4", "d6"):   # the fine-tune over from scratch without each other seed (43, 44)
        for s, v in zip((43, 44), J["edge"][f"{D} F/S all"]["control"]):
            out[D][f"F/S_no{s}"] = f(v["ratio"])
        out[D]["F/S_all"] = f(J["edge"][f"{D} F/S all"]["all"]["ratio"])
    def cut(a, k, seed):   # an arm against from scratch with that from-scratch seed left out (None: none)
        v, own = J["earlier"][f"d{k} scr/{a}"], 43 if a == "ftLoff43vbfix" else PARENT_SEED
        return v["all"] if seed is None else v["without"] if seed == own else v["control"][[x for x in SEEDS if x != own].index(seed)]
    for name, seed in (("all", None), ("no42", 42), ("no43", 43), ("no44", 44)):   # pretrained arms below from scratch beyond the band
        n = {a: {k for k in U.KS if cut(a, k, seed)["verdict"] == "above"} for a in ARMS8}
        out[f"arms_{name}"] = {"d8": sum(8 in x for x in n.values()), "three_sizes": sum(len(x) >= 3 for x in n.values()), "d5_and_d6": sum({5, 6} <= x for x in n.values())}
    v = cut("ftLddgvbfix", 6, None)   # beyond its band by the fourth figure
    out["d6"].update(ddg50k_all=float(f"{v['ratio']:.4g}"), ddg50k_all_band=float(f"{v['band']:.4g}"))
    out["d8"].update(no42_min=f(min(cut(a, 8, 42)["ratio"] for a in ARMS8)), no42_max=f(max(cut(a, 8, 42)["ratio"] for a in ARMS8)), no42_band_max=f(max(cut(a, 8, 42)["band"] for a in ARMS8)),
                     off43_no43=f(cut("ftLoff43vbfix", 8, 43)["ratio"]), off43_no43_band=f(cut("ftLoff43vbfix", 8, 43)["band"]))
    v = J["earlier"]["d8 scr/ftLoff43vbfix"]["control"][0]   # its parent trained at 43: seed 42, not its shared one, left out
    out["d8"].update(off43_no42=f(v["ratio"]), off43_no42_band=f(v["band"]), **{f"scr_s{s}": f(J["scratch_cells"]["earlier d8 scrvbpropsrch"][str(s)]) for s in SEEDS})
    v = J["earlier"]["d5 scrvbmsesrch/ftLvbmsesrch"]["control"][0]
    out["d5"].update(mse_no43=f(v["ratio"]), mse_no43_band=f(v["band"]))
    t = {k: sum(out[g][k] for g in ("edge", "b2", "earlier")) for k in ("n", "changed")}
    c = [sum(out[g]["control"][i] for g in ("edge", "b2", "earlier")) for i in (0, 1)]
    out["total"] = {**t, "control_min": min(c), "control_max": max(c)}
    for name in ("scratch", "tuned"):   # error at seed 42 over the other two's geometric mean, and its one-standard-error factor
        for how, (m, e, n) in seed42(J, name + "_cells").items():
            out[f"seed42_{name}_{how}"] = {"factor": f(np.exp(m)), "lo": f(np.exp(m - e)), "hi": f(np.exp(m + e)), "n": n}
    for D in ("d4", "d6"):   # the fresh trunks' step-0 refits without the one that is the parent's own start
        v = [x for s, x in J["refit"][D]["S"].items() if int(s) != PARENT_SEED]
        out[D].update(refit0_S_min=f(min(v)), refit0_S_max=f(max(v)))
    if os.path.exists(W_OUT):
        W = json.load(open(W_OUT)); p = PRE + "vb_L22/trial_0000"
        c = lambda ok: [v["cos"][p] for k, v in W.items() if v and "_edge_" in k and v["file"].startswith("model_run0_step1") and ok(k, v)]
        fresh = lambda k: "_edge_ft_" not in k
        out["cos"] = {"shared_min": f(min(c(lambda k, v: fresh(k) and v["seed"] == 42))), "shared_max": f(max(c(lambda k, v: fresh(k) and v["seed"] == 42))),
                      "other_absmax": f(max(map(abs, c(lambda k, v: not fresh(k) or v["seed"] != 42))))}
    print(json.dumps(out))


def fig():
    """fine-tuned over from scratch against D_train with all three from-scratch seeds, without the parent's seed, and without each other seed.
    seed_overlap: par:uuddg-edge's pair and the fixed batch; seed_overlap_parents: par:uuddg-none's eight parents"""
    p = "parent: $2\\to2$"
    draw("seed_overlap", 2, (("edge", "d{} F/S all", "searched batch,\n" + p), ("b2", "d{} Fb2/Sb2 all", "fixed batch,\n" + p), ("b2", "d{} PT/Sb2 all", "fixed batch,\n" + p + " + tree")))
    draw("seed_overlap_parents", 3, [("earlier", "d{} scr/" + a, t) for a, t in ARMS8.items()])


def draw(name, ncols, P):
    import subprocess
    J, recs = json.load(open(OUT)), []
    for i, (g, n, _) in enumerate(P):
        for k in range(4, 9):
            if n.format(k) not in J[g]:   # par:uuddg-edge's pair was trained at 10^2 and 10^3 only
                assert g == "edge", n.format(k)
                continue
            v = J[g][n.format(k)]
            drop = 43 if "ftLoff43vbfix" in n else PARENT_SEED
            cut = {drop: v["without"], **dict(zip((s for s in SEEDS if s != drop), v["control"]))}
            for a, x, dx in [("all", v["all"], -0.1)] + [(f"no{s}", cut[s], -0.1 + 0.066 * (m + 1)) for m, s in enumerate(SEEDS)]:
                q = 1 / x["ratio"] if g == "earlier" else x["ratio"]   # "earlier" holds from scratch over the arm
                recs.append({"panel": i, "arm": a, "x": 10 ** (k / 2 + dx), "y": q, "yerr": [q - q / x["band"], q * x["band"] - q]})
    arms = {a: {"label": t, "color": c, "marker": m, "ms": 4, "line": None} for a, t, c, m in (
        ("all", "from-scratch median\nover seeds 42, 43, 44", "blue", "o"), ("no42", "without seed 42", "vermillion", "s"),
        ("no43", "without seed 43", "grey", "D"), ("no44", "without seed 44", "green", "^"))}
    spec = {"kind": "panels", "out": os.path.join(E.FIG, name), "records": recs, "arms": arms, "panels": [{"label": x[2], "hlines": [1.0]} for x in P],
            "xscale": "log", "yscale": "log", "xlabel": r"$D_{\rm train}$", "ylabel": r"$\epsilon_{\rm FT}/\epsilon_{\rm scratch}$", "xlim": [60, 17000],
            "yticks": [0.3, 0.5, 1, 2, 3], "yticklabels": ["0.3", "0.5", "1", "2", "3"], "process": E.LAB, "legend_spare": True, "ncols": ncols, "panel_loc": "upper left", "process_loc": "lower left", "ylim": [0.15, 6]}
    f = os.path.join(E.SPECS, name + ".json")
    json.dump(spec, open(f, "w"), indent=0)
    subprocess.run([sys.executable, os.path.join(E.ROOT, "tools", "plot.py"), f], check=True)


def _self_check():
    a, b = {42: 1.0, 43: 1.0, 44: 1.0}, {42: 1.0, 43: 2.0, 44: 2.2}
    r = both(a, b, False, True, 1.12)
    assert r["all"]["verdict"] == "within" and r["without"]["verdict"] == "below" and abs(r["without"]["ratio"] - 1 / 2.1) < 1e-12
    assert both(a, b, False, False, 1.12)["without"] == r["all"]


_self_check()

if __name__ == "__main__":
    {"probe": probe, "weights": weights, "read": read, "show": show, "claims": claims, "fig": fig}[sys.argv[1]]()
