"""kit_benchmark step 41's figures: e+e- -> t t~ g at the final setup against two LLoCa + Maitre factor points, and the
u u~ g g fine-tune at three seeds. From data/rerun_final/kit_zoom_kit41.json, kit_result_kit41.json (all from scratch or
fine-tuned on bulk events, three seeds an arm); points the seed median, bars the lowest to the highest seed.

    python3 analysis/kit_benchmark/kit41_figs.py [name ...]   # all when no name: err mse me2 along scalars bench ft ftbench
    python3 analysis/kit_benchmark/kit41_figs.py kit44 err mse me2 along scalars bench   # step 44: the massive antenna's arm added, "ttg44" in place of "ttg" in the names

err      seeds/finalA_ttg_<limit>: median |ln(pred/true)| per bin
mse      seeds/finalA_ttg_mse_<limit>: <ln(pred/true)^2> per bin
me2      seeds/finalA_ttg_me2_<limit>: the median ln|M|^2 of the prediction beside the truth's, their difference below
along    no figure: the prediction over the truth along the top and the share of bulk events there (JSON)
scalars  scalars/ttg_{median,mse}_seeds: median |ln| and <ln^2>, core, whole bulk, deepest bin of each limit
bench    scalars/ttg_bench_<score>_seeds: the benchmark's own scores, with the calls by seed_bars.py's rule (JSON last line)
ft       seeds/finalft_qqg_ee_uugg_me2_<limit>: the u u~ g g fine-tune against from scratch, and its <ln^2> (finalft_qqg_mse_...)
ftbench  scalars/ft_uugg_bench_<score>_seeds: the benchmark's own scores of that fine-tune"""
import json, os, re, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from kit41_read import TTG  # noqa: E402
from final_scalars import DEEP  # noqa: E402
from seed_bars import RF, ROOT, UUGG, call, deep, load, rows, stat  # noqa: E402
from seed_figs import FACTOR, FINAL, S34, STYLE, points  # noqa: E402

F, Z41, LN = "analysis/kit_benchmark/figs/rerun_final/", RF + "kit_zoom_kit41.json", np.log(10)
RUNS = {"final": "final_slim", "factor_1668": "hpo_asym_hp1668", "factor_0353": "hpo_asym_hp0353"}
ARMS = {"final": {**FINAL, "label": "slim $R$"}, "factor_1668": {**FACTOR, "label": r"LLoCa + Maitre, $\eta=0.0023$"},
        "factor_0353": {"color": "purple", "marker": "^", "label": r"LLoCa + Maitre, $\eta=0.012$"}}
LIM = {"soft_x": ("x", r"$x=2E_g/\sqrt{s}$", "soft"), "coll_tg": ("ctg", r"$1-\cos\theta_{tg}$", r"gluon along $t$"), "threshold_beta": ("beta", r"$\beta$", "threshold")}
K44 = "kit44" in sys.argv
if K44:   # step 44's arm, our setup with F_m/2 in R's antenna's place (kit_zoom_kit44.json, kit_result_kit44.json)
    RUNS = {"final": RUNS["final"], "mantenna": "final_slim_mantenna", **RUNS}
    ARMS = {"final": ARMS["final"], "mantenna": {"color": "green", "marker": "v", "label": r"slim, massive antenna"}, **ARMS}
PROC = r"$e^+e^-\to t\bar t g$"
MED, MSE = (r"$\mathrm{med}\,|\log(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})|$", r"$\langle\log^2(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})\rangle$")

M_, P_ = r"|\mathcal{M}|^2_{\rm pred}", r"|\mathcal{M}|^2_{\rm true}"
SCORES = {"bias": rf"$|\langle\log_{{10}}({M_}/{P_})\rangle|$", "p99_abs": rf"$Q_{{0.99}}\,|\log_{{10}}({M_}/{P_})|$",
      "me2_weighted_rel_err": rf"$\sum|{M_}-{P_}|\,/\,\sum{P_}$", "exponent": r"$|p_{\rm pred}-p_{\rm true}|$"}


def ttg():
    """kit_zoom's block of t t~ g, with step 44's arm merged in under kit44"""
    z = load(Z41)[TTG]
    if K44:
        n = load(RF + "kit_zoom_kit44.json")[TTG]
        assert not n.get("missing") and np.allclose(n["fams"]["coll_tg"]["all"]["truth"], z["fams"]["coll_tg"]["all"]["truth"])
        for d, e in ((z["bulk"], n["bulk"]), (z["core"]["arms"], n["core"]["arms"]),
                     *((z["fams"][f][w]["arms"], n["fams"][f][w]["arms"]) for f in LIM for w in ("all", "band") if w in z["fams"][f])):
            d["mantenna"] = e["mantenna"]
    return z


def draw(spec, out):
    out = out.replace("ttg", "ttg44") if K44 else out
    p = os.path.join(ROOT, F, out + ".spec.json")
    json.dump({**spec, "out": F + out}, open(p, "w"), indent=1)
    subprocess.run([sys.executable, "tools/plot.py", p], cwd=ROOT, check=True)


def rec(v, **k):
    m = float(np.median(v))
    return {**k, "y": m, "yerr": [m - float(min(v)), float(max(v)) - m]}


def span():
    """the range of each limit's variable over 1e5 bulk events of the generator the training set comes from"""
    from kit_ttg import M_TOP, bulk, variables
    q = variables(bulk(100000, M_TOP, np.random.default_rng(0)), M_TOP)
    return {f: {"lo": float(np.min(q[v])), "hi": float(np.max(q[v])), "label": "bulk events' range"} for f, (v, *_) in LIM.items()}


def along():
    """what the text quotes of the gluon close to a top: exp of the median ln|M|^2 of the prediction less the truth's, per bin of 1 - cos theta_tg,
    and the share of 2e5 bulk events with 1 - cos theta below 0.01 to either top"""
    from kit_ttg import M_TOP, _cos, bulk, cut, stratum
    b, out = ttg()["fams"]["coll_tg"]["all"], {}
    for a in ARMS:
        v = np.exp(LN * (np.array([r["pred"] for r in b["arms"][a]]) - b["truth"]))   # [seeds x bins]
        out[a] = {"deepest": float(np.median(v[:, 0])), "deepest_seeds": v[:, 0].tolist(), "x": b["x"], "ratio": np.median(v, axis=0).tolist()}
    q = ttg()["fams"]["coll_tg"]["band"]   # x in [0.25, 0.35]: every event passes the training cut
    out["band"] = {a: {"ratio": stat(np.exp(LN * (np.array([r["pred"][0] for r in q["arms"][a]]) - q["truth"][0]))), "lnmed": stat([r["lnmed"][0] for r in q["arms"][a]])} for a in ARMS}
    rng = np.random.default_rng(2)
    out["share_in_cut_x_0.2_0.4"] = float(np.mean(cut(stratum("coll_tg", 1e-7, 1e-6, 100000, M_TOP, rng)[0])))   # the deepest stratum as scored
    ev = bulk(200000, M_TOP, np.random.default_rng(1))
    out["share_1-cos_below_0.01"] = float(np.mean(np.minimum(1 - _cos(ev[:, 2], ev[:, 4]), 1 - _cos(ev[:, 3], ev[:, 4])) < 0.01))
    print(json.dumps(out))


def limits(kind):
    S = span()
    for fam, (_, xl, _) in LIM.items():
        b = ttg()["fams"][fam]["all"]
        base = {"kind": "metric", "xscale": "log", "xlabel": xl, "process": PROC, "xspan": S[fam], "fit_top": True, "fit_pad": 0.06, "legend": "upper left", "legend_pt": "min"}
        if kind in ("err", "mse"):
            key, u, yl, tag = ("lnmed", 1, MED, "") if kind == "err" else ("mse", LN ** 2, MSE, "mse_")
            recs = [rec([u * r[key][i] for r in b["arms"][a]], arm=a, x=x) for a in ARMS for i, x in enumerate(b["x"])]
            draw({**base, "records": recs, "arms": ARMS, "yscale": "log", "ylabel": yl, "process_loc": "lower left", "h_mult": 1.5}, f"seeds/finalA_ttg_{tag}{fam}")
            continue
        recs = [{"arm": "truth", "x": x, "y": LN * t} for x, t in zip(b["x"], b["truth"])]
        for a in ARMS:
            for i, x in enumerate(b["x"]):
                v = [LN * r["pred"][i] for r in b["arms"][a]]
                recs += [rec(v, arm=a, x=x), rec([u - LN * b["truth"][i] for u in v], arm=a, x=x, lower=True)]
        draw({**base, "records": recs, "arms": {**ARMS, "truth": {"label": "truth", "color": "black", "marker": None, "lw": 1.5, "zorder": 10}}   # last and on top: the markers hid it (cold read)
              , "ylabel": r"$\mathrm{med}\,\log|\mathcal{M}|^2$",
              "process_loc": "lower left", "h_mult": 1.5, "lower": {"ylabel": "pred $-$ truth"}}, f"seeds/finalA_ttg_me2_{fam}")


def scalars():
    for key, xl, name in (("lnmed", MED, "median"), ("mse", MSE, "mse")):
        recs = []
        for a in ARMS:
            V = rows(ttg(), a, key)
            for reg, lab in (("core", "core"), ("bulk", "whole bulk"), *((f, q[2]) for f, q in LIM.items())):
                d = rec(deep(V[reg], reg)); recs.append({"row": lab, "arm": a, "x": d["y"], "xerr": d["yerr"]})
        one(recs, xl, name)


def one(recs, xl, name):
    dy = dict(zip(ARMS, np.linspace(-0.22, 0.22, 3) if len(ARMS) == 3 else np.linspace(-0.27, 0.27, 4)))
    draw({"kind": "rows", "records": [{**d, "panel": 0} for d in recs], "arms": {a: {**s, "dy": dy[a]} for a, s in ARMS.items()}, "panels": [{"label": ""}], "xscale": "log",
          "xlabel": xl, "row_in": 0.26, "band": 3, "join": False, "legend": "upper left", "legend_pt": "min"}, f"scalars/ttg_{name}_seeds")


def bench_scores(J, runs):
    """{score: {arm: {stratum: [per seed]}}} of the benchmark's own scores, runs {arm: its tag}"""
    out = {k: {} for k in SCORES}
    for a, t in runs.items():
        rs = [J[f"kit_A_{TTG}_n100000_t1831_{t}_seeds_seed{s}"] for s in (42, 43, 44)]
        for k in SCORES:
            out[k][a] = {n.split("/")[0]: [abs(r["slopes"][n]["pred"] - r["slopes"][n]["truth"]) for r in rs] for n in rs[0]["slopes"]} if k == "exponent" else \
                {n.split("/")[1]: [abs(r["strata"][n][k]) for r in rs] for n in rs[0]["strata"]}
    return out


def bench():
    J = {**load(RF + "kit_result_kit41.json")["runs"], **(load(RF + "kit_result_kit44.json")["runs"] if K44 else {})}
    me, refs = ("mantenna", ("final", "factor_1668", "factor_0353")) if K44 else ("final", ("factor_1668", "factor_0353"))
    ALL_T = bench_scores(J, RUNS)
    lab = lambda st: "whole bulk" if st == "bulk" else next(q[2] for f, q in LIM.items() if st.startswith(f))
    out = {}
    for k, xl in SCORES.items():
        recs, T = [], ALL_T[k]
        for a in RUNS:
            for st in ("bulk", *LIM):
                n = next((q for q in T[a] if q in (st, f"{st}_1e-07_1e-06", f"{st}_0.0001_0.001") and (st != "coll_tg" or "0.0001" not in q)
                          and (st != "soft_x" or "0.0001" not in q)), None)
                if n:
                    d = rec(T[a][n]); recs.append({"row": lab(n), "arm": a, "x": d["y"], "xerr": d["yerr"]})
        one(recs, xl, "bench_" + k)
        for b in refs:
            c = {st: call(stat(T[me][st]), stat(T[b][st])) for st in T[me]}
            for st, v in c.items():
                out[f"{k}.{b}.{st}"] = {me: float(np.median(T[me][st])), "ref": float(np.median(T[b][st])), **v}
                if v["call"] == "worse":
                    print(f"WORSE {k} {b} {st}  {np.median(T[me][st]):.3g} against {np.median(T[b][st]):.3g}  R {v['R']:.3g}  bar {v['bar']:.3g}")
    for b in refs:
        q = [v["call"] for n, v in out.items() if f".{b}." in n]
        out[f"calls.{b}"] = {"better": q.count("better"), "inside": q.count("inside the bar"), "worse": q.count("worse"), "n": len(q)}
        print(b, out[f"calls.{b}"])
    print(json.dumps(out))


def ft():
    for fam in ("coll_qg_y", "coll_gg_y", "soft_x"):
        for key, tag in (("lnmed", ""), ("mse", "mse_")):
            spec = json.load(open(os.path.join(ROOT, f"{F}seeds/finalA_all_{UUGG}_{fam}.spec.json")))
            spec["arms"] = STYLE["finalft_qqg"]
            spec["records"] = points("a0", [(Z41, "slim_ft")], UUGG, fam, key) + points("a2", [(S34, "slimR_A")], UUGG, fam, key)
            if key == "mse":
                spec["ylabel"] = MSE; spec.pop("ylim", None)
            draw(spec, f"seeds/finalft_qqg_{tag}{UUGG}_{fam}")


def ftbench():
    """the benchmark's scores of the u u~ g g fine-tune against from scratch, bulk and the deepest stratum of each limit"""
    A, B = load(RF + "kit_result_kit41.json")["runs"], load(RF + "kit_result_seeds34.json")["runs"]
    R = {"a0": [v for k, v in A.items() if "_ft_ee_uugg" in k], "a2": [B[os.path.basename(k)] for k in load(RF + "runs_seeds34.json")[UUGG]["slimR_A"]]}
    assert all(len(v) == 3 for v in R.values())
    out = {}
    for k, xl in SCORES.items():
        T = {a: {} for a in R}
        for a, rs in R.items():
            for n in rs[0]["slopes" if k == "exponent" else "strata"]:
                if not n.split("/")[-2].startswith("azimuth"):
                    T[a][n.split("/")[-2]] = [abs(r["slopes"][n]["pred"] - r["slopes"][n]["truth"]) if k == "exponent" else abs(r["strata"][n][k]) for r in rs]
        recs = []
        for st, lab in DEEP[UUGG]:
            st = re.sub(r"_1e.*", "", st) if k == "exponent" else st
            for a in R:
                if st in T[a]:
                    d = rec(T[a][st]); recs.append({"panel": 0, "row": lab, "arm": a, "x": d["y"], "xerr": d["yerr"]})
        for st in T["a0"]:
            out[f"{k}.{st}"] = {"ft": float(np.median(T["a0"][st])), "scratch": float(np.median(T["a2"][st])), **call(stat(T["a0"][st]), stat(T["a2"][st]))}
        draw({"kind": "rows", "records": recs, "arms": {a: {**STYLE["finalft_qqg"][a], "dy": d} for a, d in (("a0", 0.15), ("a2", -0.15))}, "panels": [{"label": ""}], "xscale": "log",
              "xlabel": xl, "row_in": 0.26, "band": 2.5, "join": False, "legend": "upper left", "legend_pt": "min"}, f"scalars/ft_uugg_bench_{k}_seeds")
    q = [v["call"] for v in out.values()]
    out["calls"] = {"better": q.count("better"), "inside": q.count("inside the bar"), "worse": q.count("worse"), "n": len(q)}
    print(json.dumps(out))


ALL = {"err": lambda: limits("err"), "mse": lambda: limits("mse"), "me2": lambda: limits("me2"), "along": along, "scalars": scalars, "bench": bench, "ft": ft, "ftbench": ftbench}
if __name__ == "__main__":
    for n in [a for a in sys.argv[1:] if a != "kit44"] or ALL:
        ALL[n]()
