"""The numbers of docs/results.tex sec:catcase, read from the entry's committed data (interp_read.json from
interp_read.py, dtd_bias.json and dtd_cause*.json from dtd_bias.py); prints one JSON object for tools/verify_claims.py.
    python3 analysis/catalog_case/catcase_facts.py"""
import json, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
load = lambda f: json.load(open(os.path.join(D, f)))
r3 = float   # no rounding: verify_claims rounds to the digits the text shows


def main():
    R, out = load("interp_read.json"), {}
    pp = R["per_probe"]
    for k, g in R["groups"].items():
        for e in ("qn", "pid"):
            c = g["cat_" + e]
            out[f"{k}.{e}"] = {"n": c["n"], "C": r3(c["C"]), "lo": r3(c["ci95"][0]), "hi": r3(c["ci95"][1]),
                               "band": r3(c["band"]), "floor": c["floor"], "dC": r3(c["C_minus_floor"]),
                               "beyond": c["beyond_floor"]}
        for t in ("v4", "dan"):   # D = median log10(m_PDG / m_QN), one training's two embeddings
            d = g[t + "_D"]
            out[f"{k}.D_{t}"] = {"D": r3(d["D"]), "lo": r3(d["ci95"][0]), "hi": r3(d["ci95"][1])}
        both = [p for p in pp[k]["v4_qn"] if all(p in pp[k][c] for c in ("v4_pid", "dan_qn", "dan_pid"))]
        out[f"{k}.box"] = {"n": len(both), "v4_qn": r3(np.median([pp[k]["v4_qn"][p] for p in both])),
                           "dan_qn": r3(np.median([pp[k]["dan_qn"][p] for p in both]))}
    for f in ("DT", "DTD"):
        for e in ("qn", "pid"):
            c = R["floor_" + f][e]
            out[f"floor_{f}.{e}"] = {"n": c["n"], "C": r3(c["C"]), "lo": r3(c["ci95"][0]), "hi": r3(c["ci95"][1])}
        m = pp[f]
        out[f"floor_{f}.m"] = {"v4_qn": r3(np.median(list(m["v4_qn"].values()))),
                               "dan_qn": r3(np.median(list(m["dan_qn"].values()))),
                               "dan_better": int(sum(m["dan_qn"][p] < v for p, v in m["v4_qn"].items() if p in m["dan_qn"]))}
    B = load("dtd_bias.json")   # level |med Delta| and shape med|Delta - med Delta| per process and pool set
    for c in ("v4_qn", "dan_qn"):
        for dc, tag in ((True, "dan_pools"), (False, "our_pools")):
            v = [x[c] for n, x in B.items() if c in x and n.startswith("dc_") == dc]
            L, S = np.abs([e["level"] for e in v]), np.array([e["shape"] for e in v])
            out[f"ls.{c}.{tag}"] = {"level": r3(np.median(L)), "level_q90": r3(np.quantile(L, 0.9)),
                                    "shape": r3(np.median(S)), "shape_q90": r3(np.quantile(S, 0.9)),
                                    "level_above": int((L > S).sum()), "n": len(v)}
    F = load("dtd_cause_facts.json")   # r_X = [median, 2.5%, 97.5%, n] of log10(m_X / m on the twin pool)
    for k, v in F.items():
        out["cause." + k] = [r3(x) if isinstance(x, float) else x for x in v] if isinstance(v, list) else (
            r3(v) if isinstance(v, float) else v)
    A, T = load("dtd_cause.json")["processes"], load("dtd_cause_twindiag.json")["processes"]
    for c in ("v4_qn", "dan_qn"):
        for g, mm in (("differ", True), ("agree", False)):
            ks = [k for k, v in A.items() if v.get("mismatch") is mm and c in T.get(k, {})]
            out[f"twindiag.{c}.{g}"] = {"m": r3(np.median([A[k][c]["all"]["m"] for k in ks])),
                                        "m_twindiag": r3(np.median([T[k][c]["all"]["m"] for k in ks])),
                                        "m_twin": r3(np.median([A[k][c]["twin"]["m"] for k in ks])), "n": len(ks)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
