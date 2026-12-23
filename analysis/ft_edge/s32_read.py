"""ft_edge step 32 read by step32_design.txt's rules (written before any of its runs is read). All on one-loop b b~ -> Z Z, D_train 3162, 8500 steps.
    python3 analysis/ft_edge/s32_read.py gate        part A: the 16 added trials of the extended search -> data/s32_gate.json (after job_outputs.sh read their last step)
    python3 analysis/ft_edge/s32_read.py fetch       the runs' trajectory.json from CC -> data/step32_traj.json
    python3 analysis/ft_edge/s32_read.py             -> data/s32_read.json, the labels printed (test medians after cells.py and `readout.py collect s32`)
    python3 analysis/ft_edge/s32_read.py self-test
"""
import json, math, os, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s31_read as R  # noqa: E402
from s24_read import ratio  # noqa: E402

DATA, SRCH = R.DATA, "ftedge_s31_scr_bbx_zz_nlo"
RUNS, TRAJ, GATE = (os.path.join(DATA, f) for f in ("step32_runs.json", "step32_traj.json", "s32_gate.json"))
STATE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "sweeps_local", SRCH, "driver_state.json")
SIDES = {"low": (5.22e-5, 5.22e-4), "high": (1.7e-3, 7.43e-2)}   # source: the design, part A
EXTENDED = {"low": (5.22e-5 / 10 ** .5, 5.22e-4), "high": (1.7e-3, 7.43e-2 * 10 ** .5)}   # source: the design, half a decade once
PASS = 1.05e-4            # source: the design, 2 x the old pick's last-step median at the same seed
MIN_READ, EDGE = 4, 0.05  # source: the design (Cases; part A's extension rule)
SIZED = R.SIZED           # source: the design, 2.4
H_TT, B_TT, H_ZZ, B_ZZ = 0.370, 1.85, 0.157, 1.22   # source: the design, step 31's gains on t t~ and Z Z with their bands
FOUR, MORE = (43, 44, 45, 46), (47, 48, 49, 50)
MEAS = {"val_med": lambda s: s["val"]["med_r"], "test_med": lambda s: s.get("test_med"), "val_mse": lambda s: s["val"]["mse"],
        **{g: (lambda s, g=g: s["val"]["regions"][g]) for g in ("top10_M2", "bottom50_M2", "singular10_ymin", "rest")}}
ARM = {"S_pick": "S", "LP_pick": "LP"}   # s32_submit.py's names of the second read's runs at the pick, which are more seeds of step 31's arms
gm = lambda v: float(np.exp(np.mean(np.log(v))))


def label(q, b):
    """step 31's rule as the design words it"""
    if q > b:
        return "above"
    if q < 1 / b:
        return "below"
    return "no difference as large as 2.4x" if q * b < SIZED and q / b > 1 / SIZED else "not resolved"


def gate(trials, med):
    """trials: the driver's rows; med: {hp_idx: last-step val median}. A diverged trial counts as read and does not pass; a lost one is missing"""
    new = [t for t in trials if t["idx"] >= 8]
    open_ = [t["idx"] for t in new if t["status"] not in ("observed", "failed", "lost")]
    assert not open_, f"trials {open_} have not ended"
    lr = lambda t: t["hp"]["training.lr"]
    sides = {s: EXTENDED[s] if any(EXTENDED[s][0] <= lr(t) < a or b < lr(t) <= EXTENDED[s][1] for t in new) else (a, b) for s, (a, b) in SIDES.items()}
    lone = [(t["idx"], lr(t)) for t in new if not any(lo <= lr(t) <= hi for lo, hi in sides.values())]
    assert not lone, f"trials outside both sides and their one extension: {lone}"
    out, cand = {"sides": {}, "candidates": []}, []
    for side, (lo, hi) in sides.items():
        ts = [t for t in new if lo <= lr(t) <= hi]
        # a trial the driver calls failed is a divergence only when its own message says so: anything else is a crash, to be retried
        crash = [t["idx"] for t in ts if t["status"] == "lost" or t["status"] == "failed" and not is_div(t)]
        obs = [t for t in ts if t["status"] == "observed"]
        assert all(t["hp_idx"] in med for t in obs), f"no last-step read of {[t['hp_idx'] for t in obs if t['hp_idx'] not in med]}: job_outputs.sh first"
        n = len(ts) - len(crash)
        out["sides"][side] = {"lr": [lo, hi], "extended": (lo, hi) != SIDES[side], "n_read": n, "diverged": [t["idx"] for t in ts if t["status"] == "failed" and t["idx"] not in crash], "missing": crash, "tested": n >= MIN_READ,
                              "trials": [{"idx": t["idx"], "hp_idx": t["hp_idx"], "hp": t["hp"], "val_loss": t["val_loss"], "med": med[t["hp_idx"]]} for t in obs]}
        cand += [dict(x, side=side) for x in out["sides"][side]["trials"]] if n >= MIN_READ else []
    if cand:
        a, b = min(cand, key=lambda x: x["val_loss"]), min(cand, key=lambda x: x["med"])
        for c in [a] + ([b] if b["idx"] != a["idx"] else []):
            lo, hi = sides[c["side"]]
            u = math.log(c["hp"]["training.lr"] / lo) / math.log(hi / lo)
            end = bool(u < EDGE if c["side"] == "low" else u > 1 - EDGE)
            c.update(passes=bool(c["med"] <= PASS), at_the_outer_end=end, extend_the_side=end and not out["sides"][c["side"]]["extended"])   # once; after that it is told
            out["candidates"].append(c)
    return out


def is_div(t):
    return any(w in f"{t.get('cause')} {t.get('error')}".lower() for w in ("training diverged", "non-finite"))


def outputs(hps):
    """{hp_idx: last-step val median} from job_outputs.sh's files on CC"""
    out = {}
    for h in hps:
        f = f"runs/ftedge_s22_outputs/{SRCH}_trial_{h:04d}.json"
        p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", f"cat {f}"], capture_output=True, text=True, timeout=120)
        i = p.stdout.find("{")
        if i < 0:
            print("no read:", f, p.stdout[-200:]); continue
        e = [s["med_r"] for s in json.loads(p.stdout[i:p.stdout.rindex("}") + 1])["steps"] if s["step"] == 8500]
        assert len(e) == 1, f
        out[h] = e[0]
    return out


def load():
    """{arm: {seed: steps}} of step 32's runs beside step 31's S, SP, LP on the same process; and the runs without a trajectory"""
    import readout as RO
    tr, _ = R.load()
    out, none = {a: tr[a] for a in ("S", "SP", "LP")}, []
    meta, x = RO.load("s32")
    test = {meta[k]["run_dir"]: float(np.median(np.abs(v["r"].astype(float)))) for k, v in x.items()}
    t = json.load(open(TRAJ))
    for r in (x for x in json.load(open(RUNS)) if x["rid"]):
        st = t.get(r["run_dir"], {}).get("steps")
        if st:
            st[-1]["test_med"] = test.get(r["run_dir"])
            out.setdefault(ARM.get(r["arm"], r["arm"]), {})[r["seed"]] = st   # a rerun comes later in the file
        else:
            none.append(f"{r['arm']} {r['seed']} {r['run_dir']}")
    return out, none


def cmp(tr, x, y, seeds=FOUR):
    """q(x, y), its band and label in every measure"""
    out, sub = {}, {a: {s: st for s, st in tr.get(a, {}).items() if s in seeds} for a in (x, y)}
    for m, g in MEAS.items():
        a, b = R.E(sub, x, g), R.E(sub, y, g)
        if a is not None and b is not None:
            q, bd = ratio(a, b)
            out[m] = {"q": q, "b": bd, "label": label(q, bd), "n": [len(a), len(b)]}
    return out


def at0(tr, a):
    return np.array([st[0]["refit_blocks"]["b7"] for s, st in sorted(tr[a].items()) if s in FOUR and st[0]["step"] == 0])


def mid(st):
    """geometric mean over blocks 1 to 5 of the distance from the start"""
    return gm([st["dist_rel"][f"block{i}"] for i in range(1, 6)])


def part(q, b):
    """the settings' part of the larger gain, as a range"""
    r, br = H_TT / H_ZZ, math.exp(math.hypot(math.log(B_TT), math.log(B_ZZ)))
    lo, hi = math.log(q / b) / math.log(r * br), math.log(q * b) / math.log(r / br)
    return [min(1.0, max(0.0, lo)), min(1.0, max(0.0, hi))]


def settings_label(q, b):
    if q > b:
        return "the settings carry part of the larger gain"
    if q < 1 / b:
        return "the gain is larger still at t t~'s settings: they do not explain it"
    return "the settings alone do not make the difference" if q * b < H_TT / H_ZZ else "not resolved"


def lead(q, b):
    return {"below": "the fine-tune keeps its lead at the best of the settings tried, all chosen by searches for the network from scratch",
            "above": "the lead is undone"}.get(label(q, b), "no lead established")


def start_label(f, c):
    if f < SIZED:
        return "the start was not changed enough to test it"
    return {"above": "a worse start ends worse: consistent with the start's fit setting the gain", "below": "a worse start ends better"}.get(
        c["label"], f"a worse start leaves no resolved trace at the end ({c['label']})")


def read(tr, passed=()):
    """passed: the hp_idx of the candidates that passed the gate; a candidate whose runs went out is read whatever a later gate says"""
    out = {"not_read": [f"{a} {s} at step {st[-1]['step']}" for a, d in tr.items() for s, st in d.items() if st[-1]["step"] != 8500 or "val" not in st[-1]],
           "E": {a: {"gmean": gm(v), "lo": float(v.min()), "hi": float(v.max()), "n": len(v)} for a, d in tr.items()
                 if (v := R.E({a: {s: st for s, st in d.items() if s in FOUR}}, a)) is not None}}
    n = lambda a: out["E"][a]["n"] if a in out["E"] else sum(st[-1]["step"] == 8500 and "val" in st[-1] for s, st in tr.get(a, {}).items() if s in FOUR)
    full = lambda a: n(a) == 4   # the design: S* and LP* are chosen among arms with four seeds; every other label takes three (Cases)
    short = lambda *arms: [f"{a} has {n(a)} seeds, 3 needed" for a in arms if n(a) < 3]
    cands = sorted({int(h) for h in passed} | {int(m[1]) for a in tr if (m := re.fullmatch(r"(?:S|LP)_hp(\d+)", a))})
    sets = {"pick": ("S", "LP"), "ttset": ("S_ttset", "LP_ttset"), **{f"hp{h}": (f"S_hp{h}", f"LP_hp{h}") for h in cands}}
    ok = {k: p for k, p in sets.items() if all(full(a) for a in p)}
    out["incomplete_settings"] = {k: {a: n(a) for a in p} for k, p in sets.items() if k not in ok}   # not among S* and LP*'s settings; their own ratios are under u and w when three seeds are in
    if ok:
        three = {k: p for k, p in sets.items() if not short(*p)}
        A = out["A"] = {"u": {k: cmp(tr, p[0], "S") for k, p in three.items() if k.startswith("hp")}, "w_at_each_setting": {k: cmp(tr, p[1], p[0]) for k, p in three.items()}}
        s, lp = (min((p[k] for p in ok.values()), key=lambda a: out["E"][a]["gmean"]) for k in (0, 1))
        A.update(S_star=s, LP_star=lp, w_star=cmp(tr, lp, s))
        v = A["w_star"]["val_med"]
        A["label"] = lead(v["q"], v["b"])
        if A["label"] == "no lead established" and (more := second(tr, (s, lp))):   # its one second read
            A["second_read"] = more
            if more["read"]:
                A["w_star_more_seeds"] = cmp(tr, lp, s, FOUR + MORE)
    if no := short("LP_ttset", "SP_ttset"):
        out["B"] = {"label": None, "why": no}
    else:
        h, h0 = cmp(tr, "LP_ttset", "SP_ttset"), cmp(tr, "LP", "SP")
        q, b = h["val_med"]["q"] / h0["val_med"]["q"], math.exp(math.hypot(math.log(h["val_med"]["b"]), math.log(h0["val_med"]["b"])))
        B = out["B"] = {"h": h, "x": {"q": q, "b": b, "label": settings_label(q, b), "n": h["val_med"]["n"]}, "w": cmp(tr, "LP_ttset", "S_ttset"), "c": cmp(tr, "SP_ttset", "S_ttset")}
        if q > b:
            B["part"] = part(q, b)
        if B["x"]["label"] == "not resolved" and (more := second(tr, ("LP_ttset", "SP_ttset"))):
            B["second_read"] = more
            if more["read"]:
                h8 = cmp(tr, "LP_ttset", "SP_ttset", FOUR + MORE)["val_med"]
                q8, b8 = h8["q"] / h0["val_med"]["q"], math.exp(math.hypot(math.log(h8["b"]), math.log(h0["val_med"]["b"])))
                B["x_more_seeds"] = {"q": q8, "b": b8, "label": settings_label(q8, b8), "n": h8["n"]}
        q, b = ratio(R.E(tr4(tr), "LP_ttset", mid), R.E(tr4(tr), "SP_ttset", mid))
        B["blocks"] = {"q": q, "b": b, "label": "the pattern goes with the process" if q > b else "with the settings" if q < 1 / b else "not resolved"}
    if no := short("LPh"):
        out["C"] = {"label": None, "why": no}
    else:
        f, fb = ratio(at0(tr, "LPh"), at0(tr, "LP")); c = cmp(tr, "LPh", "LP")
        out["C"] = {"f": {"q": f, "b": fb}, "c": c, "label": start_label(f, c["val_med"]), "n": c["val_med"]["n"]}
    return out


def second(tr, arms):
    """the seeds of the one second read: None when none went out, else per arm which ended; it is read from 3 new seeds an arm, as the design's Cases allow"""
    got = {a: [s for s in MORE if s in tr[a] and R.E({a: dict.fromkeys(range(3), tr[a][s])}, a) is not None] for a in arms}
    return {"seeds": got, "read": all(len(v) >= 3 for v in got.values())} if any(got.values()) else None


def tr4(tr):
    return {a: {s: st for s, st in d.items() if s in FOUR} for a, d in tr.items()}


def along(tr):
    """ratios at every common read: the val median, the fit on the last block, each block's distance from the start; and the CKA (descriptive)"""
    tr, out = tr4(tr), {"ratios": {}, "cka": {}}
    val = {"val_med": lambda s: s["val"]["med_r"], "last_block": lambda s: s["refit_blocks"]["b7"]}
    move = {**{f"block{j}": (lambda s, j=j: s["dist_rel"][f"block{j}"]) for j in range(8)}, "mid": mid}
    by = {a: {k: [s for st in d.values() for s in st if s["step"] == k and "val" in s] for k in sorted({s["step"] for st in d.values() for s in st})} for a, d in tr.items()}
    for x, y in [("LP", "SP"), ("LP", "S"), ("LPh", "LP")] + [(f"{a}_{t}", f"{b}_{t}") for t in sorted({a.split("_")[1] for a in tr if "_" in a}) for a, b in (("LP", "SP"), ("LP", "S"), ("SP", "S"))]:
        if x in by and y in by:
            for m, f in {**val, **move}.items():
                for k in sorted(set(by[x]) & set(by[y])):
                    a, b = ([f(s) for s in by[z][k]] for z in (x, y))
                    if min(len(a), len(b)) >= 3 and (k > 1 or m in val):
                        q, bd = ratio(np.array(a), np.array(b))
                        out["ratios"].setdefault(f"{x}/{y}", {}).setdefault(m, {})[k] = {"q": q, "b": bd}
    for a, d in by.items():
        out["cka"][a] = {k: {"mean": float(np.mean(v)), "lo": min(v), "hi": max(v)} for k, r in d.items() if (v := [R.CKA(s) for s in r])}
    return out


def main():
    tr, none = load()
    n = [c["hp_idx"] for c in json.load(open(GATE))["candidates"] if c["passes"]] if os.path.exists(GATE) else []
    out = {**read(tr, n), "no_trajectory": none, "gate_read": os.path.exists(GATE), "along": along(tr)}
    json.dump(out, open(os.path.join(DATA, "s32_read.json"), "w"), indent=1)
    print(json.dumps(out))


def self_test():
    assert [label(*x) for x in ((3, 2), (.4, 2), (1.1, 2), (2.2, 2.3), (.5, 2.1))] == ["above", "below", "no difference as large as 2.4x", "not resolved", "not resolved"]
    T = lambda i, lr, vl, st="observed", **k: dict(idx=i, hp_idx=i + 100, hp={"training.lr": lr, "training.batchsize": 300}, val_loss=vl, status=st, **k)
    lows, highs = [1.0e-4, 2e-4, 3e-4, 5e-4], [2e-3, 6e-3, 3e-2, 7.4e-2]
    tr = [T(0, 7.1e-4, 1e-6)] + [T(8 + i, x, 1e-4 * (i + 1)) for i, x in enumerate(lows)] + [T(12 + i, x, 5e-4) for i, x in enumerate(highs)]
    med = {t["hp_idx"]: 3e-4 for t in tr}
    g = gate(tr, {**med, 115: 9e-5})
    assert [(c["idx"], c["passes"], c["extend_the_side"]) for c in g["candidates"]] == [(8, False, False), (15, True, True)], g["candidates"]   # the first 8 trials are never a candidate
    g = gate([t if t["idx"] < 13 else dict(t, status="failed", cause="RuntimeError: Training diverged: 5 consecutive non-finite-gradient steps") for t in tr], med)
    assert g["sides"]["high"]["tested"] and g["sides"]["high"]["diverged"] == [13, 14, 15] and len(g["candidates"]) == 1
    g = gate([t if t["idx"] < 15 else dict(t, status="failed", cause="disk full") for t in tr], {**med, 112: 1e-6})
    more = [T(16, 3e-5, 1e-5), T(17, 1.8e-5, 1e-3), T(18, 4e-5, 1e-3)]   # the low side's one extension: its trials count, and its end is not extended again
    g2 = gate(tr + more, {**med, 116: 9e-5, 117: 3e-4, 118: 3e-4})
    assert g2["sides"]["low"]["extended"] and g2["sides"]["low"]["n_read"] == 7 and not g2["sides"]["high"]["extended"] and g2["candidates"][0]["idx"] == 16
    g2 = gate(tr + [T(16, 1.66e-5, 1e-5)], {**med, 116: 9e-5})["candidates"][0]
    assert g2["at_the_outer_end"] and not g2["extend_the_side"]
    for x in (1e-3, 1e-5):   # between the sides, and beyond the extension
        try:
            gate(tr + [T(16, x, 1e-5)], {**med, 116: 9e-5})
        except AssertionError as e:
            assert "outside both sides" in str(e)
        else:
            raise AssertionError(f"a trial at lr {x} was dropped silently")
    assert not g["sides"]["high"]["tested"] and g["sides"]["high"]["missing"] == [15] and all(c["side"] == "low" for c in g["candidates"])   # the short side is not gated, the other is
    assert [lead(*x) for x in ((.5, 1.4), (2, 1.4), (.8, 1.5))] == [
        "the fine-tune keeps its lead at the best of the settings tried, all chosen by searches for the network from scratch", "the lead is undone", "no lead established"]
    assert [settings_label(*x) for x in ((2, 1.4), (.5, 1.4), (1.1, 1.4), (1.6, 1.7))] == [
        "the settings carry part of the larger gain", "the gain is larger still at t t~'s settings: they do not explain it", "the settings alone do not make the difference", "not resolved"]
    p = part(2.0, 1.4)
    assert 0 < p[0] < 1 and p[1] == 1.0
    assert start_label(1.2, {"label": "above"}).startswith("the start was not") and "ends worse" in start_label(5, {"label": "above"})
    j = (1.0, 1.05, 0.95, 1.02)
    st = lambda e, d, f, k=1.0: [dict(step=s, val={"med_r": e, "mse": e * e, "regions": dict.fromkeys(("top10_M2", "bottom50_M2", "singular10_ymin", "rest"), e)}, refit_blocks={"b7": f},
                                      dist_rel={f"block{i}": d for i in range(8)}, step_rel={f"block{i}": d for i in range(8)}, cka={"b0": k}) for s in (0, 885, 8500)]
    arm = lambda e, d=.1, f=1.0, seeds=FOUR: {s: st(e * x, d * x, f * x) for s, x in zip(seeds, j)}
    w = {"S": arm(7e-5), "SP": arm(2.5e-4), "LP": arm(4e-5, f=.1), "S_ttset": arm(6e-5), "SP_ttset": arm(3e-4), "LP_ttset": arm(1.1e-4, .08), "LPh": arm(1e-4, f=.5),
         "S_hp15": arm(2e-5), "LP_hp15": arm(5e-5), "S_hp8": arm(1e-5, seeds=FOUR[:3]), "LP_hp8": arm(1e-5)}
    r = read(w, (8, 15))
    assert r["A"]["S_star"] == "S_hp15" and r["A"]["LP_star"] == "LP" and r["A"]["label"] == "the lead is undone" and r["incomplete_settings"] == {"hp8": {"S_hp8": 3, "LP_hp8": 4}} and "hp8" in r["A"]["u"]
    assert r["B"]["x"]["label"].startswith("the settings carry") and r["B"]["blocks"]["label"] == "with the settings" and r["C"]["f"]["q"] > 2.4 and "ends worse" in r["C"]["label"]
    assert along(w)["ratios"]["LP_ttset/SP_ttset"]["mid"][8500]["q"] < 1 and 0 in along(w)["ratios"]["LPh/LP"]["last_block"]
    x = {**w, "S_hp15": arm(4.1e-5), "LP_hp15": arm(5e-5)}
    x["LP"] = {**x["LP"], **arm(3e-5, seeds=MORE)}; x["S_hp15"] = {**x["S_hp15"], **arm(4.2e-5, seeds=MORE)}
    r = read(x)   # a candidate whose runs went out is read without the gate
    assert r["A"]["label"] == "no lead established" and r["A"]["w_star_more_seeds"]["val_med"]["n"] == [8, 8] and r["A"]["w_star_more_seeds"]["val_med"]["q"] < r["A"]["w_star"]["val_med"]["q"] and r["E"]["LP"]["n"] == 4
    del x["LP"][47], x["LP"][48]
    r = read(x)["A"]
    assert r["second_read"] == {"seeds": {"S_hp15": [47, 48, 49, 50], "LP": [49, 50]}, "read": False} and "w_star_more_seeds" not in r
    r = read({**w, "SP_ttset": arm(3e-4, seeds=FOUR[:3]), "LPh": arm(1e-4, f=.5, seeds=FOUR[:3])})   # one lost seed keeps a label, two do not
    assert r["B"]["x"]["n"] == [4, 3] and r["B"]["x"]["label"] and r["C"]["n"] == [3, 4] and r["C"]["label"]
    r = read({**w, "SP_ttset": arm(3e-4, seeds=FOUR[:2]), "LPh": arm(1e-4, seeds=FOUR[:2])})
    assert r["B"]["label"] is None and r["B"]["why"] == ["SP_ttset has 2 seeds, 3 needed"] and r["C"]["why"] == ["LPh has 2 seeds, 3 needed"]
    # the launcher's own names end in the arms read() looks for, with no index used twice
    import tempfile
    import s32_submit as SU
    with tempfile.TemporaryDirectory() as d:
        SU.GATE = os.path.join(d, "g.json")
        json.dump({"candidates": [{"idx": i, "hp_idx": h, "hp": {"training.batchsize": 300, "training.lr": 1e-4}, "passes": True, "extend_the_side": False} for i, h in ((8, 2022), (30, 15))]}, open(SU.GATE, "w"))
        arms = [r[1] for r in SU.rows("A")]
        assert arms == ["S_hp2022", "LP_hp2022", "S_hp15", "LP_hp15"]
        ex = SU.rows("A", ("S_pick", "LP_hp15"))
        assert sorted(ARM.get(r[1], r[1]) for r in ex) == ["LP_hp15", "S"] and all(r[4] == MORE for r in ex)
        SU.pick = lambda: ({"training.batchsize": 610, "training.lr": 7e-4}, 1699)
        used = [(r[0], r[3] + k + j) for r in SU.rows("A") + SU.rows("B") for k in (0, 4) for j in range(4)]
        used += [(r[0], r[3] + 8 + k + j) for q in (("S_pick", "LP_pick"), ("S_hp15", "LP_hp2022"), ("S_ttset", "LP_ttset")) for r in SU.rows("A", q) for k in (0, 4) for j in range(4)]
        assert len(used) == len(set(used)), "two runs share a trial index"
    print("self-test ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["gate"]:
        t = list(json.load(open(STATE))["trials"].values())
        g = gate(t, outputs([x["hp_idx"] for x in t if x["idx"] >= 8 and x["status"] == "observed"]))
        json.dump(g, open(GATE, "w"), indent=1)
        print(json.dumps(g, indent=1))
    elif sys.argv[1:] == ["fetch"]:
        R.fetch(RUNS, TRAJ)
    elif sys.argv[1:] == ["self-test"]:
        self_test()
    else:
        main()
