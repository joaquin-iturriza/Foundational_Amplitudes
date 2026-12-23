"""ft_edge step 26's outcome (step26_design.txt, the rules of A, B and C), written before any pool, start or momentum file was read.
    python3 analysis/ft_edge/s26_read.py --fetch     runs/ftedge_s26_start on CC -> the same directory here
    python3 analysis/ft_edge/s26_read.py             data/s26_read.json; a part whose files are missing is named, not read
    python3 analysis/ft_edge/s26_read.py --self-test
"""
import base64, itertools, json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s26_edge as E  # noqa: E402
from s22b_read import band, gm, r3  # noqa: E402

DATA, REMOTE = os.path.join(HERE, "data"), "runs/ftedge_s26_start"
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), REMOTE)
T, K_B = 34000, 3540   # source: the design, as every threshold below
name = lambda rd: "_".join(rd.rstrip("/").split("/")[1:3])
one = lambda x, y=None: float(np.exp(2 * np.std(np.log(x) - (0 if y is None else np.log(y)), ddof=1) / len(x) ** 0.5))   # b, paired by seed


def runs():
    """{(arm, seed): run dir}: step 21's S, SPatS, LP, C, step 22's SP*, LP*, step 27's unchanged LP at 45-47, step 26's filled runs"""
    out = {}
    for f, arms in (("step21_runs.json", ("S", "SPatS", "LP", "C")), ("step22_runs.json", ("SPs", "LPs")), ("step27_runs.json", ("LP",)), ("step26_runs.json", ("LP_fill", "SPatS_fill"))):
        p = os.path.join(DATA, f)
        for r in json.load(open(p)) if os.path.exists(p) else []:
            if r["arm"] in arms and r.get("rid"):
                out[r["arm"], r["seed"]] = r["run_dir"]
    return out


def fetch():
    os.makedirs(OUT, exist_ok=True)
    sh = lambda c: subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", c], capture_output=True, text=True, timeout=300).stdout
    for f in sh(f"ls {REMOTE}").split():
        if f.endswith((".npz", ".json")) and not os.path.exists(os.path.join(OUT, f)):
            line = [x for x in sh(f"echo; echo FT $(base64 -w0 {REMOTE}/{f})").splitlines() if x.startswith("FT ")]
            open(os.path.join(OUT, f), "wb").write(base64.b64decode(line[0][3:], validate=True))
            print("fetched", f)


def pool_values():
    """{arm: {seed: {step: {set: value}}}}: the geometric mean of |ln r| on the design's sets, m2 on O, on all unseen events; steps as kept"""
    pool = {k: v.astype(float) for k, v in np.load(E.NPZ).items()}
    hull = np.array(json.load(open(os.path.join(DATA, "s26_hull_rows.json"))))
    sets, out = {}, {}
    for (a, s), rd in runs().items():
        f = os.path.join(OUT, name(rd) + "_pool.npz")
        if not os.path.exists(f):
            continue
        if s not in sets:
            new = np.ones(E.N_POOL, bool); new[E.draw(s)] = new[hull] = False
            sets[s] = {n: m & new for n, m in E.sets(s, pool, hull, pool["q"], pool["c"]).items()} | {"unseen": new}
        z, v = np.load(f), sets[s]
        for k, r in zip(z["steps"], z["lnr"].astype(float)):
            assert np.isfinite(r).all(), (a, s, k)
            d = {n: float(np.exp(np.log(np.abs(r[m]) + 1e-12).mean())) for n, m in v.items()}
            d |= {"m2_O": float((r[v["O_ang"] | v["O_end"]] ** 2).mean()), "m2": float((r[v["unseen"]] ** 2).mean()), "rise_inside": d["in99"] / d["mid"]}
            out.setdefault(a, {}).setdefault(s, {})[int(k)] = d
    return out, {s: {n: int(m.sum()) for n, m in v.items()} for s, v in sets.items()}


def ratio(v, x, y, m, seeds):
    """g_x/g_y at T over the seeds both hold, its band paired by seed; None below 3"""
    ss = [s for s in seeds if all(T in v.get(a, {}).get(s, {}) for a in (x, y))]
    if len(ss) < 3:
        return None
    p, q = ([v[a][s][T][m] for s in ss] for a in (x, y))
    return {"ratio": gm(p) / gm(q), "band": one(p, q), "seeds": ss}


over = lambda r: r["ratio"] > r["band"]


def a0(ls, lc, cs):
    if None in (ls, lc, cs):
        return "no label"
    own, pre = over(ls) and over(lc), over(ls) and over(cs)
    return "; ".join(["the fitted head's own"] * own + ["the pretraining's"] * pre) or "no excess of the fine-tune resolved"


def a1(f):
    return "no label" if f is None else "extrapolation: the error falls when the sample reaches the ends" if f["ratio"] < 1 / f["band"] else "rises" if over(f) else "not resolved"


def a2(p, q):
    if len(p) < 3 or len(q) < 3:
        return {"label": "no label"}
    r, b = gm(p) / gm(q), band(p, q)
    return {"ratio": r, "band": b, "label": "the fine-tune leads on the squared error too" if r < 1 / b else "the reversal stays" if r > b else "not resolved"}


def part_a():
    v, n = pool_values()
    ls, few = range(42, 48), range(42, 45)
    out = {"n_events": n, "g": {a: {s: {k: {m: r3(x) for m, x in d.items()} for k, d in ks.items()} for s, ks in ss.items()} for a, ss in v.items()}, "A0": {}, "A1": {}}
    for m in ("O_ang", "O_end"):
        q = {"LP/SPatS": ratio(v, "LP", "SPatS", m, ls), "LP/C": ratio(v, "LP", "C", m, few), "C/SPatS": ratio(v, "C", "SPatS", m, few)}
        out["A0"][m] = {**q, "label": a0(*q.values())}
    for a, ss in (("LP", few), ("SPatS", ls)):
        for m in ("O_ang", "O_end", "mid"):
            f = ratio(v, a + "_fill", a, m, ss)
            out["A1"][f"{a} {m}"] = {**(f or {}), "label": a1(f)}
        out.setdefault("m2_O", {})[a] = ratio(v, a + "_fill", a, "m2_O", ss)
    at = lambda a: [d[T]["m2"] for d in v.get(a, {}).values() if T in d]
    out["A2"] = a2(at("LP_fill"), at("SPatS_fill"))
    return out


def perm(x, y):
    """one-sided exact permutation p of mean(x) > mean(y)"""
    z, n = np.r_[x, y], len(x)
    d = [z[list(i)].mean() - np.delete(z, list(i)).mean() for i in itertools.combinations(range(len(z)), n)]
    return float(np.mean(np.array(d) >= np.mean(x) - np.mean(y) - 1e-12))


def part_b():
    t, p, d, cos = {}, {}, {}, {}
    for (a, s), rd in runs().items():
        f = os.path.join(OUT, name(rd) + "_start.json")
        if os.path.exists(f):
            j = json.load(open(f))
            cos[a, s] = j["cos_with"]
            for r in j["steps"]:
                if not r.get("missing"):
                    for w, x in ((t, np.mean(list(r["cka_parent"].values()))), (p, r["p_parent"]), (d, r["d"])):
                        w.setdefault(a, {}).setdefault(r["step"], {})[s] = float(x)
    ps = {}
    for x, y in (("LP", "SPatS"), ("LPs", "SPs")):
        ps[x] = {k: r3(perm(list(t[x][k].values()), list(t[y][k].values()))) for k in t.get(x, {}) if len(t[x][k]) == 3 and len(t.get(y, {}).get(k, {})) == 6}
    out = {"t": t, "p_parent": p, "d": d, "p_values": ps}
    if K_B not in ps["LP"] or K_B not in ps["LPs"]:
        return {**out, "B0": "no label", "B1": "no label"}
    out["B0"] = "the read sees a start" if ps["LP"][K_B] < 0.05 else "the read cannot see a start"
    if ps["LP"][K_B] < 0.05:
        hit = ps["LPs"][K_B] < 0.05
        out["B1"] = "a trace of the start is left at the end of the warmup" if hit else "no trace resolved at 3540, while the decay alone would leave 0.59 of the start"
        if not hit:
            ks = [k for k in sorted(ps["LPs"]) if k <= K_B]
            out["k_l"] = next(k for k in ks if all(ps["LPs"][q] >= 0.05 for q in ks if q >= k))
    else:
        out["B1"] = "no label"
    nul = p["SPs"]
    out["p_resolved"] = {k: {s: not min(nul[k].values()) <= x <= max(nul[k].values()) for s, x in v.items()} for k, v in p["LPs"].items() if k in nul}
    out["cos"] = {a: {k: [r3(x) for (b, s), c in cos.items() if b == a for n, x in c.get(k, {}).items() if n in {name(rd) for (e, _), rd in runs().items() if e == a}]
                      for k in (str(K_B), str(T))} for a in ("LPs", "SPs", "LP", "SPatS")}
    return out


def part_c():
    """|buf| and s: the rms over the last 60 of the 100 steps, in R, in the rise and in the still read alike"""
    v = {}
    for (a, s), rd in runs().items():
        f = os.path.join(OUT, name(rd) + "_momentum.json")
        if os.path.exists(f):
            j = json.load(open(f))
            for r in j["reads"]:
                if not r.get("missing"):
                    rms = float(np.sqrt(np.mean(np.array(r["grad_muon"][-60:]) ** 2)))
                    b = float(np.sqrt(np.mean(np.array(r["buffer"][-60:]) ** 2)))
                    v.setdefault(a, {}).setdefault((r["step"], r["mode"]), {})[s] = {"buf": b, "s": rms, "R": b * (1 - j["momentum"] ** 2) ** 0.5 / rms}
    out = {}
    for a, w in v.items():
        x, y, z = (w.get(k, {}) for k in ((23320, "schedule"), (T, "schedule"), (23320, "still")))
        ss = sorted(set(x) & set(y) & set(z))
        o = out[a] = {"values": {f"{k} {m}": {s: {n: r3(q) for n, q in d.items()} for s, d in e.items()} for (k, m), e in w.items()}, "seeds": ss, "label": "no label"}
        if len(ss) >= 3:
            g = lambda e, n: gm([e[s][n] for s in ss])
            rise, share = g(y, "buf") / g(x, "buf"), float(np.log(g(y, "R") / g(x, "R")) / np.log(g(y, "buf") / g(x, "buf")))
            o.update(rise=r3(rise), share=r3(share), still=r3(g(z, "buf") / g(x, "buf")),
                     label="the gradients stop cancelling" if share >= 0.75 else "more of the clipped gradient falls on the blocks" if share <= 0.25 else "both",
                     still_label="holding the weights still is enough" if g(z, "buf") / g(x, "buf") >= rise ** 0.5 else "not enough")
    return out


def main():
    out = {"A": part_a(), "B": part_b(), "C": part_c()}
    have = set(os.listdir(OUT))
    out["missing"] = sorted(name(rd) + e for (a, s), rd in runs().items() for e, on in (("_pool.npz", a in ("S", "SPatS", "LP", "C", "LP_fill", "SPatS_fill")),
                            ("_start.json", a in ("SPs", "LPs", "SPatS") or (a == "LP" and s < 45)), ("_momentum.json", s < 45 and a in ("S", "SPatS", "LP", "SPs", "LPs"))) if on and name(rd) + e not in have)
    json.dump(out, open(os.path.join(DATA, "s26_read.json"), "w"), indent=1)
    print(json.dumps({"A0": {m: x["label"] for m, x in out["A"]["A0"].items()}, "A1": out["A"]["A1"], "A2": out["A"]["A2"], "B": {k: out["B"].get(k) for k in ("B0", "B1", "k_l", "p_values")},
                      "C": {a: {k: x for k, x in o.items() if k != "values"} for a, o in out["C"].items()}, "missing": out["missing"]}, indent=1))


def self_test():
    r = lambda q, b: {"ratio": q, "band": b}
    assert a0(r(3, 2), r(3, 2), r(1, 2)) == "the fitted head's own" and a0(r(3, 2), r(1, 2), r(3, 2)) == "the pretraining's"
    assert a0(r(3, 4), r(3, 2), r(3, 2)).startswith("no excess") and ";" in a0(r(3, 2), r(3, 2), r(3, 2)) and a0(None, r(3, 2), r(1, 2)) == "no label"
    assert a1(r(.3, 2)).startswith("extrap") and a1(r(3, 2)) == "rises" and a1(r(.6, 2)) == "not resolved"
    assert a2([1, 1.1, 1.2], [5, 6, 7, 5, 6, 7])["label"].startswith("the fine-tune leads") and a2([1, 2], [1, 2, 3])["label"] == "no label"
    assert abs(perm([7, 8, 9], [1, 2, 3, 4, 5, 6]) - 1 / 84) < 1e-9 and perm([1, 2, 3], [4, 5, 6, 7, 8, 9]) == 1
    assert abs(one([1, 2, 4], [1, 2, 4]) - 1) < 1e-12
    print("ok")


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else fetch() if "--fetch" in sys.argv else main()
