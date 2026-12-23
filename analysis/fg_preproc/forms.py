"""fg_preproc [14]: candidate forms of F_g with one rule for processes with and without external gluons, checked on the
targets alone (no network): the jump of the level ln(|M|^2/F) when a gluon is added, and what each form keeps of F_g's
gain elsewhere.

    python analysis/fg_preproc/forms.py fetch      CPU job on CC (call again once it has ended): data/fg_forms.json
    python analysis/fg_preproc/forms.py read       the statistics and the pick by RULE
    python analysis/fg_preproc/forms.py selftest

Every form is F = U * R^[..] * X, U = s_hat^(4-N) N_c^(L+n_g) / IDEN, R = F_R's antenna, X over the kept diagrams d of
couplings c_d times the factors of the lines R does not hold. "held": gluon lines, colourless lines with colour on both
sides, quark lines with a gluon at one of their vertices except a top decaying into something colourless (sections 3 and
7 of Suprio's second note, backups/suprio_requests/2026-12-09_fg_note1.txt).

  R      F_R
  g      F_g as it is (tools/target_fg.py)
  s3     his section 3: with external gluons R mean_d[c_d prod_(not held) P]; without, F_g
  star   his section 7: sum over distinct terms of c prod_(not held) pi, times R with external gluons, 1 without
         (without: every line is outside R, as his "R = 1 without")
  gall   F_g's gluon rule everywhere: R mean_d[c_d prod_(outside_R) P] with and without external gluons
  s3all  section 3's rule everywhere: R mean_d[c_d prod_(not held) P] with and without external gluons
  s3sum  s3all with the sum over distinct terms in place of the mean
  stall  s3sum with section 7's line factors pi in place of P

RULE (written 2026-12-23, before any form was evaluated; J = the change of the median of T = ln(|M|^2/F) from a trained
tree process to the same process plus one final gluon):
  gate 1, "what F_R does for gluons": F = F_R on every pure-QCD process with an external gluon (|ln F - ln F_R| < 1e-6);
  gate 2, the jump is gone: median |J| over the 9 held-out processes that are a trained process plus one gluon is at
          most F_R's median |J| there + 1, and so is the largest |J| of the pairs holding a colourless line between
          two quark lines (d s~ -> c~ g u u u~ among them) against F_R's largest there;
  gate 3, "things that work for other cases": over the trained processes without an external gluon, the median spread
          (half the 16-84% range) of T is nearer F_g's than F_R's;
  pick: of the forms through the three gates, the smallest median |particle-count-fit miss| of T on the 27 held-out
          processes with a gluon and no trained neighbour; within 10%, the earlier in the list above.
  No form through the gates: the next form is designed; none is trained.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "tools")]
import target_fg as T  # noqa: E402

FORMS = ("R", "g", "s3", "star", "gall", "s3all", "s3sum", "stall")
Q = [0.02, 0.16, 0.5, 0.84, 0.98]


def gluon_flags(path, card):
    """per kept diagram, per line in load_process's order: a gluon line at one of the line's two vertices"""
    cd = T._card(card)
    sp = json.load(open(path))["subprocesses"][0]
    dgs = [d for d in sp["diagrams"] if d.get("diagram_type", "tree") != "loop"]
    if not dgs:
        dgs = [d for d in sp["diagrams"]
               if not any(abs(e["pdg"]) in T.UNPHYSICAL or abs(e["pdg"]) >= 9000000 for e in d["edges"])]
    out = []
    for d in dgs:
        at = [[abs(e["pdg"]) for e in d["edges"] if i in (e["u"], e["v"])] for i in range(len(d["nodes"]))]
        if any(T.vertex_log_c2(at[i], cd)[0] == float("-inf") for i, nd in enumerate(d["nodes"]) if nd["kind"] == "vertex"):
            continue
        out.append([21 in at[e["u"]] + at[e["v"]] for e in d["edges"] if not (e["external"] or e.get("in_loop"))])
    return out


def held(pdg, ew_decay, colour_both, gluon_at_vertex):
    if pdg == 21:
        return True
    if pdg in T.COLOURLESS:
        return colour_both
    return gluon_at_vertex and not (pdg == 6 and ew_decay)


def line_P(p, pdg, sv, proc, shat, clip=1e-24):
    """target_fg.log_props's line factor"""
    m, g = proc["mass"].get(pdg, 0.0), proc["width"].get(pdg, 0.0)
    q = np.einsum("l,nlc->nc", sv, p)
    d2 = (T._mdot(q, q) - m * m) ** 2 + (m * g) ** 2
    return -0.5 * (2.0 if pdg in T.BOSONS else 1.0) * np.log(np.maximum(d2, clip * shat ** 2) / shat ** 2)


def line_pi(p, pdg, sv, proc, shat, sign, clip=1e-24):
    """section 7's line factor pi_e (eq. 9)"""
    m, g = proc["mass"].get(pdg, 0.0), proc["width"].get(pdg, 0.0)
    out, side = sign > 0, sv != 0
    sides = [s for s in (side, ~side) if np.all(out[s])]        # timelike: a side with outgoing particles only
    inv = lambda s: T._mdot(*(2 * [p[:, s].sum(1)]))
    q2 = inv(sides[0]) if sides else T._mdot(*(2 * [np.einsum("l,nlc->nc", sv, p)]))
    aq = np.maximum(np.abs(q2), 1e-12 * shat)
    d2 = np.maximum((q2 - m * m) ** 2 + (m * g) ** 2, clip * shat ** 2)
    if pdg not in T.BOSONS:
        return np.log(shat * (aq + m * m) / d2)
    if sides:
        mdec = sum(proc["mass"].get(abs(proc["pdgs"][i]), 0.0) for i in np.where(sides[0])[0])
        if m == 0 or m > mdec:
            return np.log(shat * aq / d2)
    elif m == 0:
        mx2 = np.max([np.maximum(inv(s & out), 0.0) for s in (side, ~side)], axis=0)
        return np.log(shat ** 2 / (aq * (mx2 + aq)))
    return np.log(shat ** 2 / d2)


def log_forms(p, alpha_s, proc, flags, lnR, uci, lnFR):
    """{form: ln F per event}"""
    p = np.asarray(p, np.float64)
    tot = p[:, 0] + p[:, 1]
    shat = T._mdot(tot, tot)
    lgs2 = np.log(4 * np.pi * np.asarray(alpha_s, np.float64))
    sign = np.where(np.arange(p.shape[1]) < 2, -1.0, 1.0)
    glu = proc["has_gluon"]
    cache = {}

    def fac(kind, pdg, sv):
        k = (kind, pdg, tuple(sv))
        if k not in cache:
            cache[k] = line_P(p, pdg, sv, proc, shat) if kind == "P" else line_pi(p, pdg, sv, proc, shat, sign)
        return cache[k]

    terms = {k: [] for k in ("old", "s3", "all")}
    dist = {("P", "s3"): {}, ("pi", "s3"): {}, ("pi", "all"): {}}
    for dg, fl in zip(proc["diagrams"], flags, strict=True):
        c = dg["lc2"] + dg["ngs"] * lgs2 - dg["ndim"] * np.log(shat)
        sets = {"old": [], "s3": [], "all": []}
        for (pdg, sv, ew, both), g in zip(dg["lines"], fl, strict=True):
            sets["all"].append((pdg, sv))
            if T.outside_R(pdg, ew, both):
                sets["old"].append((pdg, sv))
            if not held(pdg, ew, both, g):
                sets["s3"].append((pdg, sv))
        for k in terms:
            terms[k].append(c + sum(fac("P", *l) for l in sets[k]))
        for (kind, k), dd in dist.items():
            key = (round(dg["lc2"], 9), dg["ngs"], dg["ndim"], tuple(sorted((a, tuple(s)) for a, s in sets[k])))
            if key not in dd:
                dd[key] = c + sum(fac(kind, *l) for l in sets[k])
    lse = lambda x: T.logsumexp(np.stack(list(x)), axis=0)
    mean = lambda k: lse(terms[k]) - math.log(len(terms[k]))
    nog = uci + lse(terms["all"])                                    # F_g without external gluons
    return {"R": lnFR,
            "g": uci + lnR + mean("old") if glu else nog,
            "s3": uci + lnR + mean("s3") if glu else nog,
            "star": uci + lnR + lse(dist[("pi", "s3")].values()) if glu else uci + lse(dist[("pi", "all")].values()),
            "gall": uci + lnR + mean("old"),
            "s3all": uci + lnR + mean("s3"),
            "s3sum": uci + lnR + lse(dist[("P", "s3")].values()),
            "stall": uci + lnR + lse(dist[("pi", "s3")].values())}


REMOTE = r'''
import json, os, sys, logging
import numpy as np
from omegaconf import OmegaConf, open_dict
logging.disable(logging.WARNING)
import experiment as X
from analysis.common.readers import find_pool, split_pool
from data_mmap import load_alphas
sys.path[:0] = ["tools", "analysis/fg_preproc"]
import target_fg as T, forms as W, math
cfg0, NEV, sets = OmegaConf.load(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3])
res = {}
for tag, recipe in sets:
    cfg = cfg0.copy()
    with open_dict(cfg):
        cfg.data.processes_file = os.path.abspath(recipe)
        cfg.data.source = "recipes"
    e = X.AmplitudeExperiment(cfg)
    X.resolve_target_keys(e.cfg)
    X.resolve_model_block(e.cfg)
    e._resolve_recipe_config()
    e._slot_pdgs_by_name = {}
    specs = {s["name"]: s for s in e._recipe_specs}
    for name in e.cfg.data.dataset:
        if name in res:
            res[name]["sets"].append(tag)
            continue
        r = {"sets": [tag]}
        try:
            sq = tuple(specs[name]["sqrts"]) if specs[name].get("sqrts") else None
            roles = ["val", "test"] if tag == "train" else ["test", "val"]
            pool = next((p for ro in roles for p in [find_pool(name, sqrts=sq, role=ro, any_window=True)] if p), None)
            rows = np.load(pool, mmap_mode="r")
            n = (rows.shape[1] - 1) // 5
            mom, pid, amp = split_pool(np.asarray(rows[:NEV]), n)
            mom = np.asarray(mom, np.float64)
            al = np.asarray(load_alphas(pool), dtype=np.float64)[:len(amp)]
            e._slot_pdgs_by_name[name] = [int(x) for x in pid[0]]
            e._fg_inner = True
            try:
                lnFR = -np.asarray(e._physics_logF(name, mom, alphas=al), dtype=np.float64)
            finally:
                e._fg_inner = False
            pdgs, path = e._fg_legs_path(name)
            card = T.run_card(e, name)
            proc = T.load_process(name, registry_pdgs=tuple(pdgs), path=path, card=card)
            trip = sum(1 <= abs(q) <= 6 and (q > 0) == (i > 1) for i, q in enumerate(pdgs))
            ng = sum(q == 21 for q in pdgs)
            lnR = np.asarray(e._antenna_log(name, mom), np.float64) - (trip + ng) * math.log(3.0) if trip + ng else np.zeros(len(mom))
            uci = T._units_colour_iden(e, name, mom, pdgs, trip, ng)
            F = W.log_forms(mom, al, proc, W.gluon_flags(path, card), lnR, uci, lnFR)
            run = -np.asarray(e._physics_logF(name, mom, alphas=al), dtype=np.float64)
            lm = np.log(np.abs(amp.astype(np.float64)))
            lines = [l for d in proc["diagrams"] for l in d["lines"]]
            r.update({"pdgs": [int(q) for q in pdgs], "n": int(len(lm)), "nd": len(proc["diagrams"]),
                      "check_g": float(np.abs(F["g"] - run).max()),
                      "both": any(a in T.COLOURLESS and b for a, _, _, b in lines),
                      "qcd": all(abs(q) <= 6 or q == 21 for q in pdgs) and all(l[0] == 21 or l[0] <= 6 for l in lines),
                      "maxdR": {k: float(np.abs(F[k] - lnFR).max()) for k in F},
                      "T": {k: [float(x) for x in np.quantile(lm - v, W.Q)] for k, v in F.items()}})
        except Exception as err:
            r["error"] = f"{type(err).__name__}: {str(err)[:200]}"
        res[name] = r
print("FGFORMS " + json.dumps(res))
'''


def read():
    import fails as F
    import pair_why as W
    D = json.load(open(os.path.join(HERE, "data", "fg_forms.json")))["processes"]
    bad = [n for n, v in D.items() if "error" in v or v["check_g"] > 1e-6]
    print(len(D), "processes; errors or F_g off the run's:", len(bad), [(n, D[n].get("error")) for n in bad[:8]])
    D = {n: v for n, v in D.items() if n not in bad}
    rows, grp, _, _ = W.level_data()
    L = F.load()[2]
    nine = W.gluon_added(rows, L)
    P27 = [n for n in rows if grp[n] == 2 and 21 in L[n]["pdgs"]]
    tr = [n for n, v in D.items() if "train" in v["sets"] and not n.endswith("_loop")]
    key = lambda q: (tuple(q[:2]), tuple(sorted(q[2:])))
    plain = lambda n: not n.endswith(("_loop", "_nlo")) and "__" not in n
    base = {key(D[n]["pdgs"]): n for n in tr if plain(n)}
    pairs = {n: base[k] for n, v in D.items() if plain(n) and v["pdgs"].count(21) == 1 and 21 in v["pdgs"][2:]
             for k in [key([q for q in v["pdgs"] if q != 21])] if k in base}
    both = {n: m for n, m in pairs.items() if D[n]["both"]}
    nog = [n for n in tr if 21 not in D[n]["pdgs"]]
    qcd = [n for n, v in D.items() if v["qcd"] and 21 in v["pdgs"]]
    med = lambda n, f: D[n]["T"][f][2]
    X = np.array([F.content_features(D[n]["pdgs"]) for n in tr])
    out = {"n": {"pairs": len(pairs), "nine": len(nine), "both": len(both), "nog": len(nog), "qcd": len(qcd), "p27": len(P27)}}
    for f in FORMS:
        J = lambda S: np.array([med(n, f) - med(m, f) for n, m in S.items()])
        w = W.ridge(X, np.array([med(n, f) for n in tr]))
        miss = lambda S: float(np.median([abs(med(n, f) - F.content_features(D[n]["pdgs"]) @ w) for n in S]))
        sp = lambda S: float(np.median([(D[n]["T"][f][3] - D[n]["T"][f][1]) / 2 for n in S]))
        out[f] = {"qcd_max": max(D[n]["maxdR"][f] for n in qcd), "J9": float(np.median(abs(J(nine)))),
                  "J_all": float(np.median(abs(J(pairs)))), "J_all_sd": float(np.subtract(*np.quantile(J(pairs), [.84, .16])) / 2),
                  "J_both_max": float(abs(J(both)).max()), "J_both_med": float(np.median(abs(J(both)))),
                  "spread_nog": sp(nog), "spread_nog_both": sp([n for n in nog if D[n]["both"]]),
                  "spread_glu": sp([n for n in tr if 21 in D[n]["pdgs"]]), "miss27": miss(P27),
                  "miss18": miss([n for n in P27 if n not in nine]), "miss9": miss(nine),
                  "fit_rms": float(np.sqrt(np.mean([(med(n, f) - x @ w) ** 2 for n, x in zip(tr, X)])))}
    r, g = out["R"], out["g"]
    ok = []
    for f in FORMS[1:]:
        o = out[f]
        o["gates"] = [o["qcd_max"] < 1e-6, o["J9"] <= r["J9"] + 1 and o["J_both_max"] <= r["J_both_max"] + 1,
                      abs(o["spread_nog"] - g["spread_nog"]) < abs(o["spread_nog"] - r["spread_nog"])]
        if all(o["gates"]):
            ok.append(f)
    best = min((out[f]["miss27"] for f in ok), default=None)
    out["pick"] = next((f for f in ok if out[f]["miss27"] <= 1.1 * best), None)
    json.dump(out, open(os.path.join(HERE, "data", "fg_forms_read.json"), "w"), indent=1)
    print(out["n"])
    cols = [k for k in out["R"]]
    print("form  " + " ".join(f"{c[:10]:>10}" for c in cols))
    for f in FORMS:
        print(f"{f:6}" + " ".join(f"{out[f][c]:10.3g}" for c in cols), out[f].get("gates", ""))
    print("pick:", out["pick"])
    for n, m in nine.items():
        print(n, {f: round(med(n, f) - med(m, f), 2) for f in FORMS})
    return out


def selftest():
    """a colourless process q q~ -> Z H (one line, Z*): every rule-3 form equals F_g there; its line factors by hand"""
    rng = np.random.default_rng(0)
    k = np.array([100.0, 50.0, 30.0])
    E = 300.0
    a = np.r_[math.sqrt(k @ k + T.MZ ** 2), k]
    b = np.r_[2 * E - a[0], -k]
    p = np.stack([[E, 0, 0, E], [E, 0, 0, -E], a, b])[None]
    proc = {"pdgs": [2, -2, 23, 25], "has_gluon": False, "mass": dict(T.MASS), "width": dict(T.WIDTH),
            "diagrams": [{"lc2": -3.0, "ngs": 0, "ndim": 1, "lines": [(23, np.array([-1.0, -1, 0, 0]), False, False)]}]}
    z = np.zeros(1)
    F = log_forms(p, np.array([.1]), proc, [[False]], z, z, z)
    s = 4 * E * E
    want = -3 - math.log(s) + math.log(s ** 2 / ((s - T.MZ ** 2) ** 2 + (T.MZ * T.WIDTH[23]) ** 2))
    for f in ("g", "s3", "gall", "s3all", "s3sum", "stall", "star"):    # Z* -> Z H is below threshold: pi = P
        assert abs(F[f][0] - want) < 1e-9, (f, F[f], want)
    assert held(1, False, True, True) and not held(1, False, True, False) and not held(6, True, True, True)
    assert held(23, False, True, False) and not held(24, False, False, False)
    import tempfile         # an incoming gluon is stored as -21: q g~ -> q g's quark line still has its gluon
    ed = lambda u, v, q, x: {"u": u, "v": v, "pdg": q, "external": x}
    nd = [{"kind": "external"}] * 4 + [{"kind": "vertex"}] * 2
    doc = {"subprocesses": [{"diagrams": [{"nodes": nd, "edges": [ed(0, 4, 2, True), ed(1, 4, -21, True), ed(4, 5, 2, False),
                                                                  ed(5, 2, 2, True), ed(5, 3, 23, True)]}]}]}
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(doc, f)
        f.flush()
        assert gluon_flags(f.name, None) == [[True]]
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:] or ["read"]
    if a[0] == "fetch":
        from fails import site_job
        res = site_job(REMOTE, "FGFORMS", "fg_forms.json", extra=("1000",), job_timeout=14400)
        print(len(res), "processes,", sum("error" in v for v in res.values()), "errors")
    else:
        {"read": read, "selftest": selftest}[a[0]]()
