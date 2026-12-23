"""ft_edge step 27 (step27_design.txt at 8c81d45cb): A, the step's size exchanged from step 3540 (seeds 42-44); B, the output layer's mean row at
lr / 37.5 from step 0 (seeds 42-47). The outcome rule as the design writes it, coded before any run ended; E, D, the bands and the share s are step 24's.
    python3 analysis/ft_edge/s27_read.py --fetch       data/step27_reads.json from CC (trajectories; A's outputs-only reads and probes)
    python3 analysis/ft_edge/s27_read.py [--claims]    data/s27_read.json
    python3 analysis/ft_edge/s27_read.py --self-test
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s24_read as A24  # noqa: E402
from s24_read import DATA, PAIRS, SEEDS, T, D, E, ended, gm, label, r3, ratio, rows  # noqa: E402

READS = os.path.join(DATA, "step27_reads.json")
PROBE = (5164, 7528, 15996, 23320)
SIX, MIN_B = tuple(range(42, 48)), 5
A = {"S_up3540": "S", "SPatS_down3540": "SPatS", "LP_down3540": "LP", "S_down3540": "S"}
PAIR = {"a": ("SPatS", "S_up3540", "SPatS"), "b": ("SPatS_down3540", "S", "SPatS"), "c": ("LP_down3540", "S", "LP")}
OK = lambda x: x is not None and 1 / 1.5 <= x <= 1.5
last = lambda row: row["refit_blocks"]["b7"]


def runs(f):
    return {(r["arm"], r["seed"]): r for r in json.load(open(os.path.join(DATA, f))) if r.get("rid")}


def fetch():
    a, b = runs("step27c_runs.json"), runs("step27_runs.json")
    n = lambda d: "_".join(d.split("/")[1:3])
    cmd = [f"echo; echo 'FT TRJ {r['run_dir']}'; cat {r['run_dir']}/trajectory.json" for r in (*a.values(), *b.values())]
    cmd += [f"echo; echo 'FT OUT {r['run_dir']}'; cat runs/ftedge_s27_check/{n(r['run_dir'])}_outs.json; "
            f"echo; echo 'FT PRB {r['run_dir']}'; cat runs/ftedge_s27_probe/{os.path.basename(r['run_dir'])}_read.json" for r in a.values()]
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", "; ".join(cmd)], capture_output=True, text=True, timeout=300)
    out = {}
    for blk in p.stdout.split("\nFT ")[1:]:
        head, body = blk.split("\n", 1)
        kind, rd = head.split()
        if body.strip().startswith("{"):
            out.setdefault(rd, {})[kind] = json.loads(body.strip())
    json.dump(out, open(READS, "w"))
    for want, rs in ((("TRJ", "OUT", "PRB"), a), (("TRJ",), b)):
        for k, r in rs.items():
            miss = set(want) - set(out.get(r["run_dir"], {}))
            if miss:
                print("MISSING", *k, r["run_dir"], sorted(miss))


step = lambda rec: {x["step"]: float(np.mean(x["df_rms_each"])) for x in rec["reads"] if x.get("df_rms_each")}   # s22_probe_read's s


def load():
    """A's runs beside step 24's and the resumed controls; the probe's change per step; the unbroken runs and B's"""
    d = json.load(open(READS))
    tr, probe = A24.load(), {}
    r21, t21 = runs("step21_runs.json"), json.load(open(os.path.join(DATA, "step21_traj.json")))
    p22 = {k[:-5]: v for k, v in json.load(open(os.path.join(DATA, "step22_probe_r2.json"))).items()}   # revision 11 reads revision 9's data
    un = {}
    for (a, s), r in r21.items():
        un.setdefault(a, {})[s] = rows(t21[r["run_dir"]]["steps"], None)
        if a in ("S", "SPatS", "LP") and s in SEEDS:
            probe.setdefault(a, {})[s] = step(p22["_".join(r["run_dir"].split("/")[1:3])])
    for (a, s), r in runs("step27c_runs.json").items():
        x = d.get(r["run_dir"], {})
        if "TRJ" in x:
            tr.setdefault(a, {})[s] = rows(x["TRJ"]["steps"], x.get("OUT"))
        if "PRB" in x:
            probe.setdefault(a, {})[s] = step(x["PRB"])
    for (a, s), r in runs("step27_runs.json").items():
        x = d.get(r["run_dir"], {})
        if "TRJ" in x:
            un.setdefault(a, {})[s] = rows(x["TRJ"]["steps"], None)
    return tr, probe, un


def paired(x, y):
    """geometric mean of the per-seed ratios and exp(2 se)"""
    l = np.log(np.asarray(x) / np.asarray(y))
    return float(np.exp(l.mean())), float(np.exp(2 * l.std(ddof=1) / np.sqrt(len(l))))


side = lambda q, b: 1 if q > b else -1 if q < 1 / b else 0
rb = lambda q, b: {"ratio": r3(q), "band": r3(b)}


def read_a(tr, probe, un):
    tr, lost = ended(tr)
    full = lambda *a: all(set(SEEDS) <= set(tr.get(x, {})) for x in a)
    out = {"pairs": {}, "lost": lost, "missing": [a for a in A if not full(a)], "edge": {}, "last_block": {}}
    pr = lambda x, y: (gm([gm([probe[x][s][k] for s in SEEDS]) / gm([probe[y][s][k] for s in SEEDS]) for k in PROBE])
                       if all(set(PROBE) <= set(probe.get(z, {}).get(s, {})) for z in (x, y) for s in SEEDS) else None)
    matched = {}
    for p, (x, y, z) in PAIR.items():
        for rd in ("mid", "end"):
            if not full(x, y):
                out["pairs"].setdefault(p, {})[rd] = {"label": "no label: fewer than 3 seeds"}
                matched[p, rd] = False
                continue
            q, b = ratio(E(tr, x, rd), E(tr, y, rd))
            q0, b0 = ratio(E(tr, z, rd), E(tr, "S", rd))
            quot = lambda u, v: None if u is None or v is None else u / v
            m = {"D_ratio": quot(D(tr, x), D(tr, y)), "D_ratio_33000": quot(D(tr, x, (33000,)), D(tr, y, (33000,))), "probe_ratio": pr(x, y)}
            need = [m[k] for k in (("D_ratio", "probe_ratio") if rd == "mid" else ("D_ratio", "D_ratio_33000", "probe_ratio"))]
            matched[p, rd] = all(map(OK, need))
            r = {"q": r3(q), "b": r3(b), "q0": r3(q0), "b0": r3(b0), **{k: v and r3(v) for k, v in m.items()}}
            if None in need or not matched[p, rd]:
                r["label"] = "no label: step not read" if None in need else "step not matched"
            elif p == "c" and rd == "end":
                r["label"] = None
            else:
                r.update(label(q, b, q0))
            out["pairs"].setdefault(p, {})[rd] = r
    # the lead at equal steps
    if full("LP_down3540", "SPatS_down3540"):
        for rd in ("mid", "end"):
            h, b = ratio(E(tr, "LP_down3540", rd), E(tr, "SPatS_down3540", rd))
            h0, c0 = ratio(E(tr, "LP", rd), E(tr, "SPatS", rd))
            out["edge"][rd] = {"h": r3(h), "b": r3(b), "control": r3(h0), "control_b": r3(c0),
                               "label": {1: "reversed", -1: "survives", 0: "no lead resolved"}[side(h, b)] if matched["b", rd] and matched["c", rd] else None}
    # question 1: the last block, never a verdict on the step for E
    for a, own in A.items():
        if full(a):
            l, b = paired([last(tr[a][s][T]) for s in SEEDS], [last(tr[own][s][T]) for s in SEEDS])
            t = {"SPatS_down3540": {-1: "the large step makes part of the last block's deficit", 1: "the small step makes it worse"},
                 "S_up3540": {1: "the large step makes part of the last block's deficit", -1: "the large step makes it better"}}.get(a)
            out["last_block"][a] = {**rb(l, b), "label": t and t.get(side(l, b), "not resolved")}
    out["combined"] = combined(tr, un, out["pairs"], matched, full)
    return out


def combined(tr, un, P, matched, full):
    """the design's (i)-(iv), at k = T; each rule needs only the runs it reads"""
    e = lambda a: E(tr, a, "end")
    if not full("SPatS_down3540", "SPatS_down") or not matched["b", "end"]:
        return {"label": None, "why": "pair b missing or its step not matched"}
    S0 = np.array([un["S"][s][T]["val"]["med_r"] for s in SEEDS])   # S unbroken; e("S") is resumed at 23320
    u, bu = paired(e("SPatS_down3540"), e("SPatS_down"))
    out = {"u": rb(u, bu)}
    if full("S_down3540"):
        qs, bqs = ratio(e("SPatS_down3540"), e("S_down3540"))
        q0, b0 = ratio(e("SPatS"), e("S"))
        kap, kap0 = paired(e("S_down3540"), e("S")), paired(e("S_down3540"), S0)
        out.update(q_s=rb(qs, bqs), q0=rb(q0, b0), kappa=rb(*kap), kappa_unbroken=rb(*kap0))
    if full("S_up3540"):
        up, up0 = paired(e("S_up3540"), e("S")), paired(e("S_up3540"), S0)
        out.update(S_up=rb(*up), S_up_unbroken=rb(*up0))
    a_ok = full("S_up3540") and matched["a", "end"]
    if u < 1 / bu:
        return {**out, "label": "(i) the large step between 3540 and 23320 makes part of the final gap", "share": r3(0.930 - P["b"]["end"]["s"])}
    if not full("S_down3540"):
        return {**out, "label": None, "why": "the small step on scratch at the target's own standardization is missing: undertraining not excluded"}
    above = [side(*x) == 1 for x in (kap, kap0)]   # (ii) and (iii) ask only whether the ratio lies above its band
    if np.log(q0 / qs) > np.hypot(np.log(bqs), np.log(b0)) and any(above):
        return {**out, "label": "(ii) the small step undertrains, and this hides what it repairs" if all(above) else "(ii) unresolved: the two controls disagree on kappa"}
    if a_ok:
        above = [side(*x) == 1 for x in (up, up0)]
        if any(above):
            return {**out, "label": "(iii) a large step after the warmup is enough to raise the final error, a small one does not repair it" if all(above)
                    else "(iii) unresolved: the two controls disagree on the large step"}
    # what the bands exclude: a repair (fall of E) stronger than u / b_u, a harm (rise of E) beyond up x b_up
    return {**out, "label": "(iv) no effect of the step after the warmup on the final gap is resolved" + ("" if a_ok else "; the large step was not read"),
            "excluded_beyond": {"u_below": r3(u / bu), **({"S_up_above": r3(up[0] * up[1])} if a_ok else {})}}


M40 = {"SPatS_down3540": "SPatS_down3540_m40", "S_down3540": "S_down3540_m40"}   # the design's one correction, of pair b alone
PEAK = 1.828482e-3   # step 21's peak lr, the unit of the lr in per_lr


def read_m40(tr, probe, un):
    """the same rule with the two runs at lr / 40.3 in the place of those at lr / 7.65; pairs a and c are as before. The design's added words on (iv)"""
    sw = lambda d: {**{k: v for k, v in d.items() if k not in M40}, **{k: d[v] for k, v in M40.items() if v in d}}
    out = read_a(sw(tr), sw(probe), un)
    c = out["combined"]
    if (c.get("label") or "").startswith("(iv)") and c["u"]["ratio"] > c["u"]["band"]:
        c["told"] = "the final error rose" + ("; no repair seen, with undertraining present" if side(*c.get("kappa", {"r": 1, "b": 2}).values()) == 1 else "")
    return {"pairs": {"b": out["pairs"]["b"]}, "missing": [M40[a] for a in out["missing"] if a in M40], "combined": c, "last_block": {a: out["last_block"].get(a) for a in M40}}


def small_lr(tr):
    """no label: at k = T each small lr on both standardizations. q_s the gap at one equal small lr, kappa its cost at the target's own standardization, u and own the error against
    the exchange from 23320 and the unchanged run"""
    out = {}
    for n, f in (("by7p65", lambda a: a), ("by40p3", M40.get)):
        x, y = f("SPatS_down3540"), f("S_down3540")
        if all(set(SEEDS) <= set(tr.get(a, {})) for a in (x, y)):
            e = lambda a: E(tr, a, "end")
            out[n] = {"q_s": rb(*ratio(e(x), e(y))), "kappa": rb(*paired(e(y), e("S"))), "u": rb(*paired(e(x), e("SPatS_down"))), "own": rb(*paired(e(x), e("SPatS")))}
    return out


def LR(tr, un, a, s, k):
    """the lr of the step from k; the unchanged runs' before 23320 from their unbroken trajectories"""
    return (tr[a][s].get(k) or un[a][s][k])["lr"][0]


def per_lr(tr, probe, un, more=(), each=False):
    """after the first read, no label: D over the lr of that step in units of PEAK, per arm and step, geometric mean over the seeds (each: the seeds): how much one step at one lr moves the output"""
    out = {}
    for a in (*A24.CTL, *A, *M40.values(), *more):
        if set(SEEDS) <= set(tr.get(a, {})):
            y = {k: [probe[a][s][k] / LR(tr, un, a, s, k) for s in SEEDS] for k in PROBE
                 if all(k in probe.get(a, {}).get(s, {}) for s in SEEDS)}
            y |= {k + 1: [tr[a][s][k + 1]["D"] / LR(tr, un, a, s, k) for s in SEEDS] for k in A24.PAIRS if all(tr[a][s][k + 1].get("D") for s in SEEDS)}
            out[a] = {k: [x * PEAK for x in v] if each else r3(gm(v) * PEAK) for k, v in sorted(y.items())}
    return out


def read_b(un):
    good, lost = {}, []
    for a in ("S", "SPatS", "LP", "SPatS_head0", "LP_head0"):
        for s, x in un.get(a, {}).items():
            v = x.get(T, {}).get("val", {}).get("med_r")
            if v is not None and np.isfinite(v):
                good.setdefault(a, {})[s] = x
            else:
                lost.append({"arm": a, "seed": s, "first_step_not_finite": next((k for k in sorted(x) if k > 0 and not np.isfinite(x[k].get("val", {}).get("med_r") or np.nan)), None)})
    lost += [{"arm": a, "seed": s, "no_trajectory": True} for a in ("SPatS_head0", "LP_head0", "LP") for s in SIX if s not in un.get(a, {})]
    T3 = {"LP_head0/LP": ("the slower output row lowers the fine-tune's final error", "raises it", "not resolved", True),
          "SPatS_head0/SPatS": ("the slower output row lowers the final error from scratch", "raises it", "not resolved", True),
          "LP_head0/SPatS_head0": ("the fine-tune keeps a lead with the change", "reversed", "no lead resolved", False),
          "LP_head0/S": ("the fine-tune beats scratch at the target's own standardization", "the edge is still lost", "level within the band", False),
          "LP/S": (None, None, None, False), "LP/SPatS": (None, None, None, False), "SPatS_head0/S": (None, None, None, False)}
    out = {"lost": lost, "ratios": {}}
    for n, (lo, hi, mid, pair) in T3.items():
        x, y = n.split("/")
        n_arm = [len(good.get(a, {})) for a in (x, y)]
        sd = sorted(set(good.get(x, {})) & set(good.get(y, {})))   # the same seeds on both sides
        if len(sd) < 2:
            out["ratios"][n] = {"n": len(sd), "n_arm": n_arm, "label": "no label: runs missing"}
            continue
        f = paired if pair else ratio
        v = {q: f([good[x][s][T]["val"][q] for s in sd], [good[y][s][T]["val"][q] for s in sd]) for q in ("med_r", "mse")}
        r = {"n": len(sd), "n_arm": n_arm, **rb(*v["med_r"]), "mse": rb(*v["mse"])}
        if lo:
            r["label"] = {-1: lo, 1: hi, 0: mid}[side(*v["med_r"])] if min(n_arm) >= MIN_B else "no label: fewer than 5 seeds"
        out["ratios"][n] = r
    out["E"] = {a: {str(k): r3(gm([x[k]["val"]["med_r"] for x in v.values()])) for k in (4, 120, 3540, 5164, T)} for a, v in good.items()}
    return out


def test_med():
    """test median at the lowest-val-loss checkpoint, each ratio with its label's band: said beside a label it contradicts"""
    import readout as RO
    v = {}
    for st in ("s21", "s22c", "s27"):
        meta, x = RO.load(st)
        for t in x:
            a, s = t.split("|")[-2].rsplit("_t", 1)[0], int(t.rsplit("|s", 1)[1])
            v[("resumed " if st == "s22c" else "") + a, s] = float(np.median(np.abs(x[t]["r"].astype(float))))
    out = {}
    for a, own, sd, f in (*((a, "resumed " + o, SEEDS, paired) for a, o in A.items()), ("LP_head0", "LP", SIX, paired), ("SPatS_head0", "SPatS", SIX, paired),
                          ("LP_head0", "SPatS_head0", SIX, ratio), ("LP_head0", "S", SIX, ratio), ("LP_down3540", "SPatS_down3540", SEEDS, ratio)):
        sd = [s for s in sd if (a, s) in v and (own, s) in v]
        out[f"{a}/{own}".replace(" ", "_")] = {"n": len(sd), **rb(*f([v[a, s] for s in sd], [v[own, s] for s in sd]))} if len(sd) > 1 else {"n": len(sd)}
    return out


def self_test():
    """worlds with known answers: the step sets the final error; it does nothing; the small step undertrains; the large step only harms"""
    rng = np.random.default_rng(1)
    d = {"S": 1., "SPatS": 7.65, "LP": 4.55, "S_up3540": 7.65, "SPatS_down3540": 1., "LP_down3540": 1., "S_down3540": 1 / 7.65, "SPatS_down": 1.}

    def world(err, drop=(), **k):
        row = lambda e, x: {"val": {"med_r": e, "mse": e * e}, "refit_blocks": {"b7": e}, "D": x}
        # seed noise of zero mean per arm: equal errors give a ratio of exactly 1
        tr = {a: {s: {q: row(err[a] * np.exp(.02 * z), x) for q in (*A24.MID, T)} for s, z in zip(SEEDS, rng.permutation([-1, 0, 1]))} for a, x in {**d, **k}.items()}
        for a in drop:
            del tr[a][44]
        probe = {a: {s: {q: x for q in PROBE} for s in SEEDS} for a, x in {**d, **k}.items()}
        return read_a(tr, probe, {"S": {s: {T: tr["S"][s][T]} for s in SEEDS}})
    base = {"S": 1., "SPatS": 5.3, "LP": 2.2, "S_up3540": 1., "SPatS_down3540": 4.7, "LP_down3540": 2.2, "S_down3540": 1., "SPatS_down": 4.7}
    lab = lambda **e: world({**base, **e})["combined"]["label"][:5]
    assert lab(SPatS_down3540=1.2).startswith("(i) ") and lab().startswith("(iv)")
    assert lab(S_down3540=3.).startswith("(ii) ") and lab(S_up3540=3.).startswith("(iii)")
    w = world(base)
    assert w["edge"]["end"]["label"] == "survives" and w["pairs"]["b"]["end"]["label"] == "open" and w["pairs"]["c"]["end"]["label"] is None
    assert world({**base, "SPatS_down3540": 1.2}, SPatS_down3540=3.)["combined"]["label"] is None   # step not matched: no verdict
    rep, nos = {**base, "SPatS_down3540": 1.2}, {**base, "S_up3540": 3.}
    assert world(rep, drop=("S_up3540", "LP_down3540", "S_down3540"))["combined"]["label"].startswith("(i) ")   # (i) reads pair b only
    assert world(base, drop=("S_down3540",))["combined"]["label"] is None
    x = world(nos, S_up3540=30.)["combined"]
    assert x["label"].endswith("the large step was not read") and "S_up_above" not in x["excluded_beyond"]
    # the pair at lr / 40.3 is read in the place of the one at 7.65, whose step is not matched: (iv) with the added words
    row = lambda e, x: {"val": {"med_r": e, "mse": e * e}, "refit_blocks": {"b7": e}, "D": x}
    z = {"S": (1., 1.), "SPatS": (5.3, 7.65), "LP": (2.2, 4.55), "SPatS_down3540": (9., 6.), "S_down3540": (2., .4), "SPatS_down": (4.7, 1.), "SPatS_down3540_m40": (11., 1.), "S_down3540_m40": (2., .1)}
    tt = {a: {s: {q: row(e * np.exp(.02 * i), x) for q in (*A24.MID, *(k + 1 for k in A24.PAIRS), T)} for i, s in enumerate(SEEDS)} for a, (e, x) in z.items()}
    pp = {a: {s: {q: x for q in PROBE} for s in SEEDS} for a, (_, x) in z.items()}
    uu = {"S": {s: {T: tt["S"][s][T]} for s in SEEDS}}
    assert read_a(tt, pp, uu)["pairs"]["b"]["end"]["label"] == "step not matched"
    m = read_m40(tt, pp, uu)
    assert m["pairs"]["b"]["end"]["label"] == "open" and m["combined"]["label"].startswith("(iv)") and m["combined"]["told"] == "the final error rose; no repair seen, with undertraining present", m
    del tt["S_down3540_m40"]
    assert read_m40(tt, pp, uu)["missing"] == ["S_down3540_m40"]
    assert world(rep, SPatS_down3540=1.504)["pairs"]["b"]["end"]["label"] == "step not matched"   # 1.504 is 1.5 at three digits
    f = lambda e: {s: {k: {"val": {"med_r": e * np.exp(.02 * rng.normal()), "mse": 1.}} for k in (4, 120, 3540, 5164, T)} for s in SIX}
    un = {"S": f(1.), "SPatS": f(5.), "LP": f(2.), "LP_head0": f(1.4), "SPatS_head0": f(4.)}
    b = read_b(un)["ratios"]
    assert b["LP_head0/LP"]["label"].startswith("the slower") and b["LP_head0/S"]["label"] == "the edge is still lost" and b["LP_head0/SPatS_head0"]["label"].startswith("the fine-tune keeps")
    del un["LP_head0"][42], un["SPatS_head0"][43]
    b = read_b(un)
    assert b["ratios"]["LP_head0/SPatS_head0"]["n_arm"] == [5, 5] and b["ratios"]["LP_head0/SPatS_head0"]["label"].startswith("the fine-tune keeps") and len(b["lost"]) == 2
    un["LP_head0"][44][T]["val"]["med_r"] = un["LP_head0"][43][T]["val"]["med_r"] = float("nan")
    b = read_b(un)
    assert b["ratios"]["LP_head0/LP"]["label"] == "no label: fewer than 5 seeds" and len(b["lost"]) == 4
    print("ok")


def main():
    tr, probe, un = load()
    good = ended(tr)[0]
    out = {"A": read_a(tr, probe, un), "A_m40": read_m40(tr, probe, un), "small_lr": small_lr(good), "per_lr": per_lr(good, probe, un), "B": read_b(un)}
    if os.path.exists(os.path.join(DATA, "reread_s27_ccin2p3.npz")):   # after `readout.py collect s27`
        out["test_med"] = test_med()
    json.dump(out, open(os.path.join(DATA, "s27_read.json"), "w"), indent=1)
    print(json.dumps(out))   # one line, read by tools/verify_claims.py


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else fetch() if "--fetch" in sys.argv else main()
