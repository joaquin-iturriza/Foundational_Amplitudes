"""Seed spread and the u u~ g g tree-parent searches of the two-loop transfer study (plan kit_twoloop_data; Joaquin
2026-12-08: "do different seeds sample a different training set? ... might be bad HPs? bad luck in the sampling?").

    python3 analysis/kit_twoloop/seed_read.py collect     # Jean Zay login read of every ho2_{scr,ftT,ftTLL} run dir
    python3 analysis/kit_twoloop/seed_read.py report      # per wide cell: outlier seed, its curve and its quantiles
    python3 analysis/kit_twoloop/seed_read.py rows        # D907 runs: seeds differ in rows, rows nest across D, val/test fixed
    python3 analysis/kit_twoloop/seed_read.py figs        # validation curves and the trials' lr against their errors
    python3 analysis/kit_twoloop/seed_read.py tll         # q q~ -> t t~ 2000, g g -> t t~ 100: tree+1L+2L seeds against the plotted bar
    python3 analysis/kit_twoloop/seed_read.py mse         # q q~ -> t t~ 2000, g g -> t t~ 316: MSE seeds against the bar, per-event error against beta, cos theta
    python3 analysis/kit_twoloop/seed_read.py spread      # u u~ g g: per-seed errors, seed spread against D_train and kept step, per-event quantiles

Per run (collect): its seed, data.seed, data.train_subsample, lr, batch, steps, parent; the validation curve
(the "Val loss: ... | step N" lines of out_0.log, step 0 left out, up to the sigma stage) and its best step; data_stats.json without the momentum keys
(mom_*: the seed's random Lorentz frames move them): equal values (rtol 1e-6, keys both runs hold) mean equal target
statistics; and
the quantiles 25/50/75/90 % of |ln(|pred|/|true|)| over the run's own sigma_stage/preds_test.npz. The sigma stage
freezes the trunk and mu (run.py sigma_stage_cfg), so it cannot move these quantiles.
Outputs hold values on KIT's data (D808/D809): only under backups/ (gitignored); stdout only otherwise.
"""
import glob, json, os, re, sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "backups", "kit_2026-12-04", "scratch_read", "seeds")
RUNS = os.path.join(OUT, "runs.json")

READ = r'''
import glob, hashlib, json, os, re, sys
import numpy as np
out = []
for d in sorted(glob.glob("runs/ho2_*_n*/trial_*")):
    m = re.match(r"runs/ho2_(scr|ftT|ftTL|ftTLL)_(uugg|ggtt|qqtt|gghh)_n(\d+)(_perm)?/(trial_\d+)(\S*)$", d)
    if not m or not os.path.exists(d + "/out_0.log") or not os.path.exists(d + "/data_stats.json"):
        continue
    steps, vals = [], []
    for ln in open(d + "/out_0.log", errors="replace"):   # the main run's validations; the sigma stage restarts at 0
        g = re.search(r"Val loss: (\S+) \| step (\d+)", ln)
        if g:
            if steps and int(g[2]) <= steps[-1]:
                break
            steps.append(int(g[2])); vals.append(float(g[1]))
    cfg = open(d + "/config.yaml").read()
    def key(block, k):   # a key of a top-level block of config.yaml (or the top level itself: block None)
        txt = cfg if block is None else (re.search(r"^" + block + r":\n((?:[ #].*\n|\n)*)", cfg, re.M) or [None, ""])[1]
        g = re.search(r"^" + ("  " if block else "") + k + r": *(.*)$", txt, re.M)
        return g.group(1).strip() if g else None
    st = json.load(open(d + "/data_stats.json"))
    q = None
    p = d + "/sigma_stage/preds_test.npz"
    if os.path.exists(p):
        z = np.load(p)
        a = np.abs(np.log(np.abs(np.ravel(z["raw_pred"])) / np.abs(np.ravel(z["raw_truth"]))))
        q = [float(np.quantile(a, f)) for f in (0.25, 0.5, 0.75, 0.9)] + [int(a.size)]
    pr, rows, hs = None, None, {}
    p = d + "/sigma_stage/preds_train.npz"
    if os.path.exists(p):
        pr = int(np.max(np.load(p)["pool_row"]))
        if key("data", "train_draw") == "seed":   # D907 runs: the rows themselves (step 25's rule)
            rows = sorted(int(x) for x in np.load(p)["pool_row"])
    for role in ("val", "test"):   # the eval sets' identity: a hash of their sorted truths
        p = d + "/sigma_stage/preds_" + role + ".npz"
        if os.path.exists(p):
            hs[role] = hashlib.sha1(np.sort(np.ravel(np.load(p)["raw_truth"])).tobytes()).hexdigest()[:16]
    out.append({"dir": d[5:], "arm": m[1], "proc": m[2], "D": int(m[3]), "perm": bool(m[4]), "trial": m[5],
                "suffix": m[6], "seed": key(None, "seed"), "data_seed": key("data", "seed"),
                "train_subsample": key("data", "train_subsample"), "lr": key("training", "lr"),
                "batch": key("training", "batchsize"), "iterations": key("training", "iterations"),
                "parent": key("fine_tune", "pretrained_path"), "val_steps": steps[1:], "val_curve": vals[1:],
                "best_step": steps[1:][int(np.argmin(vals[1:]))] if vals[1:] else None,
                "val_loss": min(vals[1:]) if vals[1:] else None, "stats": {k: v for k, v in st.items() if not k.startswith("mom_")}, "q_abs_ln": q, "max_train_row": pr,
                "train_draw": key("data", "train_draw"), "train_rows": rows, "eval_hash": hs})
print("SEEDREAD " + json.dumps(out))
'''


def collect():
    from analysis.common.readers import site_python
    runs = site_python(READ, [], "SEEDREAD", site="jeanzay", timeout=300, job=True, job_timeout=1800)   # a read of every run dir: a CPU job (D544)
    os.makedirs(OUT, exist_ok=True)
    json.dump(runs, open(RUNS, "w"))
    print(f"collect: {len(runs)} run dirs -> {RUNS}")


def seed_of(r):
    """(kind, seed) of a run dir: ('s', 42..44) a seed of the best trial or a search trial (42), ('p', s) from the
    seed-43 tree parent, as scratch_read.cells names them"""
    m = re.match(r"_reruns?(4[34])b?$|_rerunp43s(4[234])$", r["suffix"])
    if not r["suffix"]:
        return "s", 42
    if not m:
        return None, None
    return ("p", int(m[2])) if m[2] else ("s", int(m[1]))


def load():
    runs = json.load(open(RUNS))
    for r in runs:
        r["kind"], r["s"] = seed_of(r)
    return runs


def best_runs(runs):
    """{(proc, arm, D): {seed: run}} of each cell's best trial and its seed reruns (scratch of a grid-ordered file:
    its _perm search only, as scratch_read.cells), and the same from the seed-43 tree parent"""
    import scratch_read as s
    C, _ = s.cells("dir")
    want = {v: k for k, sv in C.items() for v in sv.values()}
    out = {}
    for r in runs:
        name = r["dir"].replace("/", "__")
        if name in want:
            out.setdefault(want[name], {})[r["s"]] = r
    return out


def _flat(v):
    """The numbers of a data_stats value, flattened (strings and flags as themselves)"""
    if isinstance(v, dict):
        return [x for k in sorted(v) for x in _flat(v[k])]
    if isinstance(v, (list, tuple)):
        return [x for e in v for x in _flat(e)]
    return [v]


def same_stats(a, b, rtol=1e-6):
    """Do two runs' target statistics agree on every key both hold (numbers within rtol, the rest equal)?"""
    for k in set(a) & set(b):
        x, y = _flat(a[k]), _flat(b[k])
        if len(x) != len(y):
            return False
        for u, w in zip(x, y):
            if isinstance(u, (int, float)) and isinstance(w, (int, float)) and not isinstance(u, bool):
                if not np.isclose(u, w, rtol=rtol, atol=0):
                    return False
            elif u != w:
                return False
    return True


def same_rows(runs):
    """Every run of a cell (search trials and seed reruns alike) trains on the same rows: one data.seed and one
    train_subsample per (proc, arm, D, file order, parent), target statistics equal to the first run's (same_stats),
    and the train rows its preds_train read back all below D. Returns the number of cells checked and the failures."""
    groups, bad = {}, []
    for r in runs:
        if r["kind"] is None:
            continue
        groups.setdefault((r["proc"], r["arm"], r["D"], r["perm"], r["parent"]), []).append(r)
    for k, g in groups.items():
        vals = {(r["data_seed"], r["train_subsample"]) for r in g}
        st = all(same_stats(g[0]["stats"], r["stats"]) for r in g)
        if len(vals) != 1 or not st or any(r["max_train_row"] is not None and r["max_train_row"] >= k[2] for r in g):
            bad.append((k, sorted(vals, key=str), st, [r["max_train_row"] for r in g]))
    return len(groups), bad


def same_rows_d907(runs, eval_cap=10000):
    """Step 25, the D907 rule over the runs drawn by their seed (data.train_draw=seed): (1) seeds of one cell train on
    different rows, unless the rows are the whole pool (0..D-1: the largest D_train, D911); (2) at one seed, a cell's rows
    at D sit inside its rows at every larger D (draws nest); (3) val and test are the same events in every run of a
    process. Rows are read back from preds_train (pool_row), the whole training set while D <= the eval cap
    (evaluation.train_subsample, 10000 per process); cells above it are left out of (1) and (2).
    Returns {rule: [failures]}."""
    # a zz* rerun is a launch-path probe (its own eval_subsample), never a study run
    R = [r for r in runs if r.get("train_draw") == "seed" and r.get("train_rows") is not None and "zz" not in r["suffix"]]
    bad = {"same_across_seeds": [], "not_nested": [], "eval_differs": []}
    fam = {}
    for r in R:
        m = re.match(r"_rerun([a-z]+?)(p43)?s(4\d)$", r["suffix"])
        tag, seed = (m[1] + (m[2] or ""), int(m[3])) if m else (r["suffix"], r["seed"])
        if r["D"] <= eval_cap and len(r["train_rows"]) == r["D"]:
            fam.setdefault((r["proc"], r["arm"], r["perm"], r["parent"], tag), {}).setdefault(r["D"], {})[seed] = r
    for k, byD in fam.items():
        for D, bys in byD.items():
            sets = {sd: tuple(r["train_rows"]) for sd, r in bys.items()}
            whole = all(v == tuple(range(D)) for v in sets.values())
            if len(sets) > 1 and len(set(sets.values())) < len(sets) and not whole:
                bad["same_across_seeds"].append((k, D, sorted(sets)))
        for D in byD:
            for D2 in byD:
                if D < D2:
                    for sd in set(byD[D]) & set(byD[D2]):
                        if not set(byD[D][sd]["train_rows"]) <= set(byD[D2][sd]["train_rows"]):
                            bad["not_nested"].append((k, sd, D, D2))
    for role in ("val", "test"):
        seen = {}
        for r in R:
            h = r["eval_hash"].get(role)
            if h:
                seen.setdefault((r["proc"], r["perm"]), set()).add(h)
        bad["eval_differs"] += [(k, role, sorted(v)) for k, v in seen.items() if len(v) > 1]
    return bad


def rows():
    """Step 25: the D907 rule over every collected run drawn by its seed"""
    bad = same_rows_d907(load())
    n = sum(1 for r in load() if r.get("train_draw") == "seed")
    print(f"ROWS_D907 runs drawn by seed: {n}; " + "; ".join(f"{k}: {len(v)}" for k, v in bad.items()))
    for k, v in bad.items():
        for b in v:
            print("  " + k.upper(), b)


def report():
    import scratch_read as s
    runs = load()
    n, bad = same_rows(runs)
    seeds = sorted({r["seed"] for r in runs if r["kind"]}, key=str)
    print(f"ROWS cells (proc, arm, D, parent) checked: {n}; global seeds seen {seeds}; data.seed values "
          f"{sorted({r['data_seed'] for r in runs})}; cells whose seeds differ in rows or target stats: {len(bad)}")
    for b in bad:
        print("  ROWS_DIFFER", b)
    B = best_runs(runs)
    C, P = s.cells()
    for k, v in sorted(C.items()):
        if len(v) < 3:
            continue
        y = np.array([v[sd] for sd in sorted(v)])
        if y.max() / y.min() < 2:
            continue
        med = np.median(y)
        out = max(sorted(v), key=lambda sd: abs(np.log(v[sd] / med)))
        rs = B.get(k, {})
        line = {"cell": k, "med_abs_ln": {sd: round(v[sd], 5) for sd in sorted(v)}, "outlier": out}
        for sd, r in sorted(rs.items()):
            c = np.array(r["val_curve"] or [np.nan])
            line[sd] = {"best_val": r["val_loss"], "best_step": r["best_step"], "steps": r["iterations"],
                        "last_over_best": float(c[-1] - np.nanmin(c)), "q": [round(x, 5) for x in r["q_abs_ln"][:4]]}
        if len(rs) == 3:   # do the seeds rank the same on the validation set (the search objective) as on test?
            line["order_test"] = sorted(v, key=v.get)
            line["order_val"] = sorted(rs, key=lambda sd: rs[sd]["val_loss"])
        print("WIDE " + json.dumps(line, default=str))
    low = sum(1 for v in C.values() if len(v) == 3 and min(v, key=v.get) == 42)
    print(f"SEED42_LOWEST {low} of {sum(1 for v in C.values() if len(v) == 3)} cells (chance 1/3)")


def _curve(r):
    return r["val_steps"], r["val_curve"]


def _ylim(runs, upto_min, x0=200):
    """A panel's y range: from the curves at step >= x0, either up to each run's kept checkpoint (its minimum) with
    room above, so the rise after it runs off the top (upto_min), or over the whole run without isolated spikes (the
    97th percentile or the last value, whichever is higher); the points beyond stay drawn, off the frame."""
    lo, hi = np.inf, -np.inf
    for r in runs:
        x, y = map(np.asarray, _curve(r))
        k, m = int(np.argmin(y)), x >= x0
        lo = min(lo, y[k])
        hi = max(hi, y[m & (x <= x[k])].max() if upto_min else max(np.percentile(y[m], 97), y[-1]))
    pad = 0.08 * (hi - lo)   # src: plot margin (layout), not a KIT value
    return [lo - (1 if upto_min else 3) * pad, hi + (3 if upto_min else 1) * pad]   # room below for a two-line tag


def _linticks(yl):   # one tick format in every panel: integer steps of 1, 2, 5 or 10, four to six of them
    lo, hi = yl
    st = next(t for t in (1, 2, 5, 10, 20, 50) if (hi - lo) / t <= 6)
    return list(range(int(np.ceil(lo / st)) * st, int(np.floor(hi / st)) * st + 1, st))


def _logticks(v):   # 1-2-5 ticks inside the data's range, so a log axis under a decade labels more than one
    lo, hi = min(v) / 1.15, max(v) * 1.15   # src: plot margin (layout), not a KIT value
    return [m * 10 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
            for m in (1, 2, 3, 5) if lo <= m * 10 ** e <= hi]


PLAIN = {"ggtt": "g g -> t t~", "qqtt": "q q~ -> t t~", "gghh": "g g -> H H", "uugg": "e+e- -> u u~ g g"}   # caption text
SHORT = {"scr": "scratch", "ftT": "tree", "ftTL": "tree+1L", "ftTLL": "tree+1L+2L"}   # panel tags; the caption spells out each arm
SEED_STYLE = {42: ("seed 42", "blue", "o"), 43: ("seed 43", "vermillion", "s"), 44: ("seed 44", "green", "^")}
VAL = r"$\langle (y-\mu)^2/2\sigma^2+\ln\sigma\rangle_{\rm val}+\mathrm{BCE}_{\rm sign}$"


def figs():
    import scratch_read as s
    runs = load()
    B = best_runs(runs)
    C, _ = s.cells()
    os.makedirs(OUT, exist_ok=True)
    lab = dict(s.PROC)
    arm_lab = {a: st["label"] for a, st in s.ARMS.items()}
    # (1) validation curves of every seed of each cell whose 3 seeds span a factor >= 2 in med|ln|
    wide = [k for k, v in sorted(C.items()) if len(v) == 3 and max(v.values()) / min(v.values()) >= 2]
    recs, panels = [], []
    off = []   # panels whose curves before step 200 lie above the range drawn
    for i, k in enumerate(wide):
        proc, arm, D = k
        rs = [r for sd, r in sorted(B.get(k, {}).items())]
        yl = _ylim(rs, upto_min=False)
        panels.append({"label": f"{lab[proc]}, {SHORT[arm]}\n$D_{{\\rm train}}={D}$", "ylim": yl, "yticks": _linticks(yl)})
        if any(y > yl[1] for r in rs for x, y in zip(*_curve(r)) if x < 200):
            off.append(f"{PLAIN[proc]}, {SHORT[arm]}, D_train = {D}")
        for sd, r in sorted(B.get(k, {}).items()):
            for x, y in zip(*_curve(r)):
                recs.append({"panel": i, "arm": f"s{sd}", "x": x, "y": y})
            xs, ys = _curve(r)
            recs.append({"panel": i, "arm": f"m{sd}", "x": xs[int(np.argmin(ys))], "y": float(np.min(ys))})
    arms = {f"s{sd}": {"label": l, "color": c, "marker": None, "line": "-"} for sd, (l, c, m) in SEED_STYLE.items()}
    arms.update({f"m{sd}": {"label": None, "color": c, "marker": "v", "line": ""} for sd, (l, c, m) in SEED_STYLE.items()})
    arms["key_min"] = {"label": "kept checkpoint", "color": "black", "marker": "v", "line": "", "key": True}
    cap = ("Validation loss against training step, one panel per process, arm and training-set size D_train whose three "
           "seeds end a factor 2 or more apart in the median of |ln(|M|^2_pred/|M|^2_true)| on KIT's bulk test events. "
           "Arms: \"scratch\" = trained on the target's two-loop events only; \"tree\" = fine-tuned from a model "
           "pretrained on 22 tree-level datasets; \"tree+1L+2L\" = fine-tuned from a model pretrained on those, 7 "
           "one-loop datasets and the other three KIT two-loop sets. Legend: \"seed 42\", \"seed 43\", \"seed 44\" = "
           "three trainings at the same hyperparameters; \"kept checkpoint\" (triangle) = each run's lowest validation "
           "point, the model that is scored. Every seed trains on the same D_train events. y axis: "
           "<(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign, with y the standardized target, mu and sigma the network's "
           "predicted mean and width and BCE_sign the sign classifier's cross-entropy. Each panel's y range covers the "
           "curves from step 200 on without the spikes, which run off the top"
           + ("; the first steps also run off the top in " + "; ".join(off) + "." if off else "."))
    spec = {"kind": "panels", "out": os.path.join(OUT, "wide_val_curves"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "xlabel": "training step", "ylabel": VAL,
            "yscale": "linear", "legend": "upper right", "panel_loc": "lower left"}
    s._draw(spec, spec["out"], cap)
    print("WIDE_CELLS " + json.dumps([list(k) for k in wide]))
    # (2) u u~ g g: every trial of both searches, lr against the search objective (left) and med|ln| (right)
    import yaml
    recs, panels = [], []
    BLAB = ["$B_{\\min}$", "$4B_{\\min}$", "$16B_{\\min}$", "$64B_{\\min}$"]
    Ds = [1000, 3162, 10000, 90000]
    BMIN = []
    for i, D in enumerate(Ds):
        panels += [{"label": f"$D_{{\\rm train}}={D}$", "ylabel": VAL},
                   {"label": f"$D_{{\\rm train}}={D}$", "ylabel": s.YLAB["med_abs_ln"], "yscale": "log"}]
        for arm in ("scr", "ftT"):
            sp = {x["name"]: x for x in yaml.safe_load(open(os.path.join(
                ROOT, "sweep", f"sweep_config_ho2_{arm}_uugg_n{D}.yaml")))["search_space"]}
            ch = [int(c) for c in sp["training.batchsize"]["choices"]]
            for r in runs:
                if r["proc"] == "uugg" and r["D"] == D and r["arm"] == arm and not r["suffix"]:
                    k = ch.index(int(r["batch"]))
                    recs.append({"panel": 2 * i, "arm": f"{arm}_b{k}", "x": float(r["lr"]), "y": r["val_loss"]})
                    recs.append({"panel": 2 * i + 1, "arm": f"{arm}_b{k}", "x": float(r["lr"]), "y": r["q_abs_ln"][1]})
            if arm == "scr":
                BMIN.append((D, ch))
            print("WINDOW " + json.dumps({"D": D, "arm": arm, "lr": [sp["training.lr"]["low"], sp["training.lr"]["high"]],
                                          "batch": ch}))
    for i in range(len(Ds)):
        panels[2 * i + 1]["yticks"] = _logticks([r["y"] for r in recs if r["panel"] == 2 * i + 1])
        xv = [r["x"] for r in recs if r["panel"] == 2 * i]
        e = np.arange(np.ceil(np.log10(min(xv))), np.floor(np.log10(max(xv))) + 1)
        if len(e) < 2:   # one decade tick inside: matplotlib labels every minor tick then, overlapping; 1 and 3 per decade
            panels[2 * i]["xticks"] = panels[2 * i + 1]["xticks"] = [
                m * 10 ** k for k in range(int(e[0]) - 1, int(e[-1]) + 1) for m in (1, 3)
                if min(xv) <= m * 10 ** k <= max(xv) * 3 / 2]
    short = {"scr": "scratch", "ftT": "tree parent"}
    # colour = arm, marker = batch: drawn per (arm, batch) without labels, named by key-only legend entries
    arms = {f"{a}_b{k}": {"label": None, "color": s.ARMS[a]["color"], "marker": "osD^"[k], "line": "",
                          "open": a == "scr"} for a in ("scr", "ftT") for k in range(4)}
    arms = {k: v for k, v in arms.items() if any(r["arm"] == k for r in recs)}
    arms.update({f"key_{a}": {"label": short[a], "color": s.ARMS[a]["color"], "marker": "o", "line": "",
                              "open": a == "scr", "key": True} for a in ("scr", "ftT")})
    arms.update({f"key_b{k}": {"label": f"$B={BLAB[k][1:-1]}$", "color": "black", "marker": "osD^"[k], "line": "",
                               "open": True, "key": True} for k in range(4)})
    spec = {"kind": "panels", "out": os.path.join(OUT, "uugg_trials_lr"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "xscale": "log", "yscale": "linear",
            "xlabel": r"$\eta$", "legend": "lower left", "legend_panel": 1, "panel_loc": "lower right"}
    cap = ("Left column: validation loss <(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign at the kept checkpoint against "
           "learning rate eta; right column: median of |ln(|M|^2_pred/|M|^2_true)| on KIT's bulk test events (the test set outside the "
           "soft and collinear strata) against eta; one row per training-set size D_train = 1000, 3162, 10000, 90000, for e+e- -> u u~ g g (leading "
           "colour, two-loop). Each point is one trial of the 8-trial hyperparameter search of its arm. Legend: "
           "\"scratch\" (open grey) = trained on the two-loop events only; \"tree parent\" (filled blue) = fine-tuned "
           "from a model pretrained on 22 tree-level datasets; the marker is the batch size B, \"B = B_min\", "
           "\"B = 4B_min\", \"B = 16B_min\", \"B = 64B_min\", with B_min the smallest batch offered at that D_train ("
           + ", ".join(f"{B[0]} at {D}" for D, B in BMIN) + "). y is the standardized target, mu and sigma the "
           "network's predicted mean and width, BCE_sign the sign classifier's cross-entropy. Within a row the two "
           "searches settled on different batch sizes (markers), so the gap between arms at one eta mixes the arm "
           "with the batch. The fine-tune keeps its "
           "parent's standardization of y, so the left column compares trials within an arm only; the right column "
           "compares across arms.")
    s._draw(spec, spec["out"], cap)
    # (3) u u~ g g: validation curves of the best trial's seeds, scratch beside the tree-parent fine-tune
    recs, panels = [], []
    for i, D in enumerate([3162, 10000, 90000]):
        for j, arm in enumerate(("scr", "ftT")):
            yl = _ylim(list(B.get(("uugg", arm, D), {}).values()), upto_min=True)
            panels.append({"label": f"{SHORT[arm]}, $D_{{\\rm train}}={D}$", "ylim": yl, "yticks": _linticks(yl)})
            for sd, r in sorted(B.get(("uugg", arm, D), {}).items()):
                for x, y in zip(*_curve(r)):
                    recs.append({"panel": 2 * i + j, "arm": f"s{sd}", "x": x, "y": y})
                xs, ys = _curve(r)   # the kept checkpoint: the run's lowest validation point
                recs.append({"panel": 2 * i + j, "arm": f"m{sd}", "x": xs[int(np.argmin(ys))], "y": float(np.min(ys))})
    arms = {f"s{sd}": {"label": l, "color": c, "marker": None, "line": "-"} for sd, (l, c, m) in SEED_STYLE.items()}
    arms.update({f"m{sd}": {"label": None, "color": c, "marker": "v", "line": ""} for sd, (l, c, m) in SEED_STYLE.items()})
    arms["key_min"] = {"label": "kept checkpoint", "color": "black", "marker": "v", "line": "", "key": True}
    spec = {"kind": "panels", "out": os.path.join(OUT, "uugg_val_curves"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "xlabel": "training step", "ylabel": VAL,
            "yscale": "linear", "legend": "upper right", "legend_panel": 4, "panel_loc": "lower left"}
    cap = ("Validation loss <(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign against training step for e+e- -> u u~ g g "
           "(leading colour, two-loop), at training-set size D_train = 3162 (top), 10000 (middle) and 90000 (bottom); "
           "left \"scratch\" = trained on the two-loop events only, right \"tree\" = fine-tuned from a model "
           "pretrained on 22 tree-level datasets, each at its own search's best learning rate and batch size. Legend: "
           "\"seed 42\", \"seed 43\", \"seed 44\" = three trainings at the same hyperparameters; \"kept checkpoint\" "
           "(triangle) = each run's lowest validation point, the model that is scored. Every seed trains on the same "
           "D_train events. y is the standardized target, mu and sigma the network's predicted mean and width, "
           "BCE_sign the sign classifier's cross-entropy. The fine-tune keeps its parent's standardization of y, so "
           "loss levels compare within a column only. Each panel's y range ends a little above the curves' "
           "level between step 200 and their kept checkpoint; what lies above it (the first steps of the tree runs, "
           "the late rise after the kept checkpoint) runs off the top.")
    s._draw(spec, spec["out"], cap)


EDGES = [(1, -3), (3, -3), (1, -2), (3, -2)]   # eta class edges m x 10^e: plot colour classes, light to dark


def _tex(me):
    return "10^{%d}" % me[1] if me[0] == 1 else "%d\\times10^{%d}" % me


LR_BINS = [(lo and lo[0] * 10 ** lo[1], hi and hi[0] * 10 ** hi[1],
            "$\\eta<%s$" % _tex(hi) if lo is None else "$\\eta\\geq%s$" % _tex(lo) if hi is None else
            "$%s\\leq\\eta<%s$" % (_tex(lo), _tex(hi))) for lo, hi in zip([None] + EDGES, EDGES + [None])]


def bs():
    """u u~ g g two-loop: every search trial's batch size against its test median |ln| and its search objective, one
    panel per arm and D_train, eta by colour, the search's pick ringed, every batch offered but untried dotted
    (Joaquin 2026-12-08: "can you show me the figures for the BS searches there in all cases?")"""
    import scratch_read as s
    import yaml
    from plot_style import sequence
    runs = load()
    os.makedirs(OUT, exist_ok=True)
    # tree+1L left out (Joaquin 2026-12-07 "take out the orange line from the 2 loop plots")
    Ds, arms_ = [100, 316, 1000, 3162, 10000, 90000], ["scr", "ftT", "ftTLL"]
    from matplotlib.colors import to_hex
    cols = [to_hex(c) for c in sequence(len(LR_BINS))]
    for what, ylab, ysc in (("medln", s.YLAB["med_abs_ln"], "log"), ("objective", VAL, "linear")):
        recs, panels = [], []
        for D in Ds:
            for a in arms_:
                i = len(panels)
                sp = {x["name"]: x for x in yaml.safe_load(open(os.path.join(
                    ROOT, "sweep", f"sweep_config_ho2_{a}_uugg_n{D}.yaml")))["search_space"]}
                ch = sorted(int(c) for c in sp["training.batchsize"]["choices"])
                tr = [r for r in runs if r["proc"] == "uugg" and r["D"] == D and r["arm"] == a and not r["suffix"]]
                for r in tr:
                    lr = float(r["lr"])
                    k = next(j for j, (lo, hi, _) in enumerate(LR_BINS) if (lo is None or lr >= lo) and (hi is None or lr < hi))
                    y = r["q_abs_ln"][1] if what == "medln" else r["val_loss"]
                    recs.append({"panel": i, "arm": f"lr{k}", "x": int(r["batch"]), "y": y})
                pick = min(tr, key=lambda r: r["val_loss"])   # the search's pick: lowest objective
                recs.append({"panel": i, "arm": "pick", "x": int(pick["batch"]),
                             "y": pick["q_abs_ln"][1] if what == "medln" else pick["val_loss"]})
                tried = {int(r["batch"]) for r in tr}
                T = int(pick["iterations"])
                if what == "medln":   # which batch won, per arm and D (Joaquin 2026-12-08 "does the same BS usually win?")
                    best = min(tr, key=lambda r: r["q_abs_ln"][1])
                    print("WIN " + json.dumps({"D": D, "arm": a, "steps": T, "offered": ch, "tried": sorted(tried),
                                               "won_val": int(pick["batch"]), "won_medln": int(best["batch"]),
                                               "won_is_min_offered": int(pick["batch"]) == ch[0],
                                               "won_is_min_tried": int(pick["batch"]) == min(tried)}))
                ys = [d["y"] for d in recs if d["panel"] == i]
                pn = {"label": f"{SHORT[a]}, $D_{{\\rm train}}={D}$", "xticks": ch, "xticklabels": [str(c) for c in ch],
                      "vlines": [c for c in ch if c not in tried], "ylabel": ylab if a == "scr" else None,
                      "xtop": {"ticks": ch, "ticklabels": [str(round(T * c / D)) for c in ch],
                               "label": r"epochs $=TB/D_{\rm train}$" if a == "scr" else None},
                      "yscale": ysc}
                if ysc == "log":
                    pn["yticks"] = _logticks(ys)
                panels.append(pn)
        am = {f"lr{k}": {"label": None, "color": cols[k], "marker": "o", "line": ""} for k, b in enumerate(LR_BINS)}
        am.update({f"key_lr{k}": {"label": b[2], "color": cols[k], "marker": "o", "line": "", "key": True}
                   for k, b in enumerate(LR_BINS)})
        am["pick"] = {"label": None, "color": "black", "marker": "o", "line": "", "open": True, "ms": 11}
        am["key_pick"] = {"label": "lowest validation loss", "color": "black", "marker": "o", "line": "", "open": True,
                          "ms": 11, "key": True}
        am["key_untried"] = {"label": "offered, not tried", "color": "grey", "marker": None, "line": ":", "key": True}
        spec = {"kind": "panels", "out": os.path.join(OUT, f"uugg_bs_{what}"), "records": recs, "arms": am,
                "panels": panels, "ncols": 3, "sharey": False, "xscale": "log", "xlabel": r"batch size $B$",
                "legend": "upper left", "legend_panel": 12, "panel_loc": "lower right"}   # scratch at D_train = 10000: its points sit low, clear of the legend (in the first panel it hid the top point)
        ylw = ("median of |ln(|M|^2_pred/|M|^2_true)| on KIT's bulk test events (the test set outside the soft and "
               "collinear strata)" if what == "medln" else "validation loss <(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign "
               "at the kept checkpoint, with y the standardized target, mu and sigma the network's predicted mean and "
               "width and BCE_sign the sign classifier's cross-entropy; the fine-tunes keep their parent's "
               "standardization of y, so values compare within a column only")
        cap = (f"{ylw[0].upper() + ylw[1:]} against batch size B (bottom axis) and epochs = T B / D_train (top axis, T "
               "the fixed number of training steps: 2816, 4576, 8000, 8000, 16000, 16000 from top to bottom), for "
               "e+e- -> u u~ g g (leading colour, two-loop). One row per training-set size D_train = 100, 316, 1000, "
               "3162, 10000, 90000; one column per arm: \"scratch\" = trained on the two-loop events only; \"tree\", "
               "\"tree+1L+2L\" = fine-tuned from a model pretrained on 22 tree-level datasets, or on those, 7 one-loop "
               "datasets and the other three KIT two-loop sets. Each point is one trial of "
               "the arm's 8-trial search over learning rate eta and B; its colour is eta's range, as in the legend. "
               "\"lowest validation loss\" (black ring) = the trial the search keeps. \"offered, not tried\" (dotted "
               "line) = a batch size the search could pick but never ran. The bottom-axis ticks are every batch size "
               "offered at that D_train.")
        s._draw(spec, spec["out"], cap)


ONE_LOOP = os.path.join(ROOT, "analysis", "loop_transfer_uudd", "data", "transfer_read_smix.json")   # the one-loop study's last read (D799, D818)
PEREV_UUGG = os.path.join(OUT, "perevent_uugg_allD.npz")   # scratch_read.perevent over the u u~ g g cells below D_train = 90000
QS = [k / 20 for k in (2, 5, 10, 15, 18)]   # quantiles of panel (d)
WIDE = 5 / 4   # a cell whose seed spread reaches this has a visibly wide bar: drawn in panel (d) (layout, not a KIT value)


def _abs_ln(z, d):
    """|ln(|pred|/|true|)| of run d per event, ordered by pool_row (so runs of one target align event by event)"""
    o = np.argsort(np.ravel(z[f"{d}/pool_row"]), kind="stable")
    return np.abs(np.log(np.abs(np.ravel(z[f"{d}/raw_pred"])[o]) / np.abs(np.ravel(z[f"{d}/raw_truth"])[o])))


def spread():
    """Why the u u~ g g two-loop seed bars are wide (Joaquin 2026-12-08: "I still wouldn't say you explained why the
    seed noise is so large"): per arm and D_train, the three seeds' bulk_test med|ln| with their [min, max] bar; the
    cell's seed spread max/min against D_train beside the one-loop study's cells (transfer_read_smix.json, arms
    scr/ftT/ftTL); the spread against where the kept checkpoint sits in the run (best step over T, seeds' median); and
    per cell the worst seed's |ln| quantiles over the best seed's on the same events. Stdout: per cell the seeds,
    kept steps, lr, and per-event shares of the worst-minus-best gap carried by the top 1 % and 10 % of events."""
    import scratch_read as s
    runs = load()
    B = best_runs(runs)
    C, _ = s.cells()
    Cd, _ = s.cells("dir")
    z = {}
    for f in (s.NPZ, PEREV_UUGG):
        zz = np.load(f)
        z.update({k: zz[k] for k in zz.files})
    os.makedirs(OUT, exist_ok=True)
    arms_, Ds = ["scr", "ftT", "ftTLL"], [100, 316, 1000, 3162, 10000, 90000]
    dx = {"scr": 22 / 25, "ftT": 1, "ftTLL": 113 / 100}   # x dodge of the three arms in panel (a)
    recs, cells = [], []
    for a in arms_:
        for D in Ds:
            v, rs = C[("uugg", a, D)], B[("uugg", a, D)]
            y = np.array([v[sd] for sd in sorted(v)])
            med = float(np.median(y))
            recs.append({"panel": 0, "arm": a, "x": D * dx[a], "y": med, "yerr": [med - y.min(), y.max() - med]})
            recs += [{"panel": 0, "arm": f"pt_{a}", "x": D * dx[a], "y": float(u)} for u in y]
            frac = float(np.median([r["best_step"] / int(r["iterations"]) for r in rs.values()]))
            sp = float(y.max() / y.min())
            recs.append({"panel": 1, "arm": a, "x": D, "y": sp})
            recs.append({"panel": 2, "arm": a, "x": frac, "y": sp})
            lo, hi = min(v, key=v.get), max(v, key=v.get)
            ab, aw = _abs_ln(z, Cd[("uugg", a, D)][lo]), _abs_ln(z, Cd[("uugg", a, D)][hi])
            assert ab.size == aw.size
            qr = [float(np.quantile(aw, q) / np.quantile(ab, q)) for q in QS]
            g = np.sort(np.abs(aw - ab))[::-1]
            top = {p: float(g[:max(1, int(p * g.size))].sum() / g.sum()) for p in (1 / 100, 1 / 10)}
            if sp >= WIDE:   # the cells whose bar is visibly wide: their quantile ratios in panel (d)
                recs += [{"panel": 3, "arm": f"q_{a}_{D}", "x": q, "y": r} for q, r in zip(QS, qr)]
            cells.append({"arm": a, "D": D, "spread": sp, "kept_frac": frac, "worse_share": float(np.mean(aw > ab)),
                          "q_ratio": qr, "top_share": top, "lr": float(rs[42]["lr"]), "batch": rs[42]["batch"],
                          "kept": {sd: r["best_step"] for sd, r in sorted(rs.items())}, "T": int(rs[42]["iterations"])})
            print("CELL " + json.dumps({**cells[-1], "seeds": {sd: v[sd] for sd in sorted(v)}}))
    one = json.load(open(ONE_LOOP))["cells"]
    one_by_D = {}
    for k, c in one.items():
        p, a, d = k.split("/")
        if a in ("scr", "ftT", "ftTL") and isinstance(c, dict) and "med_abs_ln" in c:
            one_by_D.setdefault(round(10 ** (int(d[1:]) / 2)), []).append(c["med_abs_ln"]["max"] / c["med_abs_ln"]["min"])
    for D, v in sorted(one_by_D.items()):
        m = float(np.median(v))
        recs.append({"panel": 1, "arm": "one", "x": D, "y": m, "yerr": [m - min(v), max(v) - m]})
    print("ONE_LOOP " + json.dumps({D: sorted(v) for D, v in sorted(one_by_D.items())}))
    am = {a: {**s.ARMS[a], "line": ""} for a in arms_}
    am.update({f"pt_{a}": {"label": None, "color": s.ARMS[a]["color"], "marker": s.ARMS[a]["marker"], "line": "",
                           "open": True} for a in arms_})
    am.update({f"q_{a}_{D}": {"label": None, "color": s.ARMS[a]["color"], "marker": s.ARMS[a]["marker"], "line": "-"}
               for a in arms_ for D in Ds})   # one line per cell
    am = {k: v for k, v in am.items() if v.get("key") or any(r["arm"] == k for r in recs)}
    am["one"] = {"label": "one-loop study, 3 processes", "color": "black", "marker": "D", "line": "", "open": True,
                 "key": True}
    SP = r"$\max_s m_s/\min_s m_s$"
    panels = [{"label": "", "ylabel": s.YLAB["med_abs_ln"], "xlabel": r"$D_{\rm train}$", "yscale": "log"},
              {"label": "", "ylabel": SP, "xlabel": r"$D_{\rm train}$", "yscale": "log", "yticks": [1, 2, 3, 5]},
              {"label": "", "ylabel": SP, "xlabel": r"$t_{\rm kept}/T$"},
              {"label": "", "ylabel": r"$Q_q^{\rm worst}/Q_q^{\rm best}$", "xlabel": r"$q$", "xticks": QS[:3] + QS[4:],
               "xticklabels": ["%g" % q for q in QS[:3] + QS[4:]]}]   # log x (shared with the other panels): the q = 3/4 label would touch the last
    spec = {"kind": "panels", "out": os.path.join(OUT, "uugg_seed_spread"), "records": recs, "arms": am,
            "panels": panels, "ncols": 2, "sharey": False, "xscale": "log", "yscale": "linear",
            "legend": "upper right", "legend_panel": 1, "panel_loc": "lower left"}
    n = np.ravel(z[f"{Cd[('uugg', 'scr', 100)][42]}/raw_truth"]).size
    wide = [c for c in cells if c["spread"] >= WIDE]
    cap = ("e+e- -> u u~ g g at leading colour, two-loop target, KIT's %d bulk test events (the test set outside the "
           "soft and collinear strata); every seed of a cell trains on the same D_train events at the same "
           "hyperparameters, the seed changing only the initialization, the batch order and the random Lorentz frames. "
           "Arms (legend): \"from scratch\" = trained on the two-loop events only; \"fine-tuned, tree parent\" = "
           "fine-tuned from a model pretrained on 22 tree-level datasets; \"fine-tuned, tree + 1- + 2-loop parent\" = "
           "from a model pretrained on those, 7 one-loop datasets and the other three KIT two-loop sets. "
           "Top left: m_s = median over events of |ln(|M|^2_pred/|M|^2_true)| for seed s = 42, 43, 44 (open markers) against "
           "training-set size D_train; filled marker the 3-seed median, bar the 3-seed [min, max], not widened by the parent-seed factor as in the transfer figure (the arms are shifted "
           "slightly along x to stay apart). "
           "Top right: the seed spread max_s m_s / min_s m_s of each cell against D_train; \"one-loop study, 3 processes\" = "
           "the same ratio in the one-loop transfer study (u u~ -> d d~, u u~ -> Z Z, g g -> t t~ at one loop; from "
           "scratch, fine-tuned from the tree parent and from the tree + one-loop parent), median over its 9 cells "
           "with their [min, max] as bar. "
           "Bottom left: the same seed spread against t_kept/T, the training step of the kept checkpoint (the lowest "
           "validation loss) over the run's T steps, median over the three seeds. "
           "Bottom right: for the %d cells whose spread is %g or more: the q-quantile of |ln(|M|^2_pred/|M|^2_true)| over the "
           "events for the worst seed over that of the best seed on the same events, Q_q^worst/Q_q^best, against q = "
           "%s on a log axis (the tick of the fourth q unlabelled); one line per cell in its arm's colour; every panel's x axis is logarithmic." % (n, len(wide), WIDE, ", ".join("%g" % q for q in QS)))
    s._draw(spec, spec["out"], cap)

TLL_CELLS = [("qqtt", 2000), ("ggtt", 100)]   # the widest tree+1L+2L bars of transfer_medln_D (Joaquin 2026-12-08)


def tll():
    """Joaquin 2026-12-08 'a spread of many orders of magnitude between seeds at the same cell for the tree + 1L + 2L
    one': per cell of TLL_CELLS, each arm's per-seed med|ln| beside the bar transfer_medln_D draws (scratch_read.bar),
    and the tree+1L+2L seeds' validation curves with their kept checkpoints. Values to stdout only (D809)."""
    import scratch_read as s
    C, P = s.cells()
    B = best_runs(load())
    lab = dict(s.PROC)
    AR = ["scr", "ftT", "ftTLL"]
    recs, panels, facts = [], [], []
    for i, (proc, D) in enumerate(TLL_CELLS):
        vals = []
        for j, arm in enumerate(AR):
            for sd, v in sorted(C[(proc, arm, D)].items()):
                recs.append({"panel": i, "arm": f"p{sd}", "x": 3 * j, "y": v})   # seeds on the arm's tick, its bar one unit right
                vals.append(v)
            med, lo, hi, f = s.bar(C, P, proc, arm, D)
            recs.append({"panel": i, "arm": "bar", "x": 3 * j + 1, "y": med, "yerr": [med - lo, hi - med]})
            vals += [lo, hi]
            v = C[(proc, arm, D)]
            print("TLLCELL " + json.dumps({"proc": proc, "D": D, "arm": arm, "seeds": v, "seed_span": max(v.values()) / min(v.values()),
                                           "f": f, "bar_span": hi / lo}))
            if arm == "ftTLL":
                facts.append((proc, D, max(v.values()) / min(v.values()), f, hi / lo))
        panels.append({"label": f"{lab[proc]}, $D_{{\\rm train}}={D}$", "yscale": "log", "ylabel": s.YLAB["med_abs_ln"],
                       "xticks": [0, 3, 6], "xticklabels": [SHORT[a] for a in AR], "yticks": [t for t in _logticks(vals) if round(t / 10 ** np.floor(np.log10(t))) in (1, 3)]})   # 1-3 ticks: 1-2-5 crowd here
    for i, (proc, D) in enumerate(TLL_CELLS):
        rs = [r for sd, r in sorted(B[(proc, "ftTLL", D)].items())]
        yl = _ylim(rs, upto_min=False)
        panels.append({"label": f"{lab[proc]}, $D_{{\\rm train}}={D}$", "ylim": yl, "yticks": _linticks(yl),
                       "ylabel": VAL, "xlabel": "training step"})
        for sd, r in sorted(B[(proc, "ftTLL", D)].items()):
            xs, ys = _curve(r)
            recs += [{"panel": 2 + i, "arm": f"s{sd}", "x": x, "y": y} for x, y in zip(xs, ys)]
            k = int(np.argmin(ys))
            recs.append({"panel": 2 + i, "arm": f"m{sd}", "x": xs[k], "y": ys[k]})
            print("TLLCURVE " + json.dumps({"proc": proc, "D": D, "seed": sd, "T": r["iterations"], "kept": xs[k],
                                            "min": ys[k], "last": ys[-1]}))
    arms = {f"p{sd}": {"label": l, "color": c, "marker": m, "line": ""} for sd, (l, c, m) in SEED_STYLE.items()}
    arms["bar"] = {"label": "3-seed range $\\times$ parent-seed factor", "color": "black", "marker": "_", "line": ""}
    arms.update({f"s{sd}": {"label": None, "color": c, "marker": None, "line": "-"} for sd, (l, c, m) in SEED_STYLE.items()})
    arms.update({f"m{sd}": {"label": None, "color": c, "marker": "v", "line": ""} for sd, (l, c, m) in SEED_STYLE.items()})
    arms["key_min"] = {"label": "kept checkpoint", "color": "black", "marker": "v", "line": "", "key": True}
    spec = {"kind": "panels", "out": os.path.join(OUT, "tll_seed_bars"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "xlabel": "", "yscale": "linear",
            "legend": "upper left", "legend_panel": 0, "panel_loc": "lower left", "room": True, "ncol": 2}
    fx = "; ".join(f"{PLAIN[p]} at D_train = {D}: seeds span {a:.1f}x, parent-seed factor {f:.2f}, bar {b:.1f}x"
                   for p, D, a, f, b in facts)
    cap = ("Top row: median over KIT's bulk test events of |ln(|M|^2_pred/|M|^2_true)| for each seed (markers, "
           "\"seed 42\", \"seed 43\", \"seed 44\" = three trainings at the search's best hyperparameters, every seed "
           "on the same D_train events) of each arm, against the arm; \"bar of the D_train figure\" = the point and "
           "bar as drawn in the figure of this error against D_train: the 3-seed median and the seeds' [min, max], "
           "for the fine-tuned arms widened on both ends by the parent-seed factor f (the tree-parent arm's 3-seed "
           "median from a seed-43 parent over that from the seed-42 parent, inverted when below 1). Left: q q~ -> t t~ "
           "at D_train = 2000; right: g g -> t t~ at D_train = 100. Arms: \"scratch\" = trained on the target's "
           "two-loop events only; \"tree\" = fine-tuned from a model pretrained on 22 tree-level datasets; "
           "\"tree+1L+2L\" = fine-tuned from a model pretrained on those, 7 one-loop datasets and the other three KIT "
           "two-loop sets. Bottom row: validation loss <(y-mu)^2/2sigma^2 + ln sigma>_val + BCE_sign against "
           "training step for the three seeds of \"tree+1L+2L\" in the cell above it; \"kept checkpoint\" "
           "(triangle) = each run's lowest validation point, the model that is scored. y is the standardized "
           "target, mu and sigma the network's predicted mean and width, BCE_sign the sign classifier's "
           "cross-entropy. Each bottom panel's y range covers the curves from step 200 on without isolated spikes; "
           "the first steps run off the top. " + fx + ".")
    s._draw(spec, spec["out"], cap)

MSE_CELLS = [("qqtt", 2000), ("ggtt", 316)]   # the widest tree+1L+2L bars of transfer_mse_D (Joaquin 2026-12-08)
PEREV_316 = os.path.join(OUT, "perevent_ggtt_n316.npz")   # scratch_read.perevent of the g g -> t t~ D_train = 316 cells (Jean Zay login read)


def _se(z, d, R):
    """(pool rows, squared error (ln|pred| - ln|true|)^2) of run d per event; rows checked against the file's ratio"""
    import scratch_read as s
    rw = np.ravel(z[f"{d}/pool_row"])
    tr = np.ravel(z[f"{d}/raw_truth"])
    assert np.isclose(tr, R[rw], rtol=1e-5).mean() > s.ROW_MATCH, d
    return rw, np.log(np.abs(np.ravel(z[f"{d}/raw_pred"])) / np.abs(tr)) ** 2


def mse():
    """Joaquin 2026-12-08 'The spread I was talking about is in the mse plots': per cell of MSE_CELLS, each arm's
    per-seed MSE(ln|M|^2) beside its seeds' [min, max] and the bar transfer_mse_D draws (scratch_read.bar on
    cells('mse_ln'), widened by the parent-seed factor), the tree arm's seed-43-parent runs as their own points
    (figure tll_mse_bars); and per tree+1L+2L seed the per-event squared error against beta and cos theta
    (tll_mse_events). Values to stdout and the gitignored captions only (D809)."""
    import h5py
    import scratch_read as s
    from checks import D2L
    C, P = s.cells("mse_ln")
    Cm, _ = s.cells()
    Cd, _ = s.cells("dir")
    z = {}
    for f in (s.NPZ, PEREV_316):
        zz = np.load(f)
        z.update({k: zz[k] for k in zz.files})
    lab = dict(s.PROC)
    AR = ["scr", "ftT", "ftTLL"]
    recs, panels, facts = [], [], []
    for i, (proc, D) in enumerate(MSE_CELLS):
        vals = []
        for j, arm in enumerate(AR):
            v = C[(proc, arm, D)]
            recs += [{"panel": i, "arm": f"p{sd}", "x": 4 * j, "y": y} for sd, y in sorted(v.items())]
            y = np.array(list(v.values()))
            med, lo, hi, f = s.bar(C, P, proc, arm, D)
            recs.append({"panel": i, "arm": "range", "x": 4 * j + 1, "y": med, "yerr": [med - y.min(), y.max() - med]})
            if f > 1:
                recs.append({"panel": i, "arm": "bar", "x": 4 * j + 2, "y": med, "yerr": [med - lo, hi - med]})
            if arm == "ftT":
                recs += [{"panel": i, "arm": f"q{sd}", "x": 4 * j, "y": y} for sd, y in sorted(P[(proc, D)].items())]
                vals += list(P[(proc, D)].values())
            vals += [lo, hi]
            m = Cm[(proc, arm, D)]
            fc = {"proc": proc, "D": D, "arm": arm, "mse": v, "med_abs_ln": m, "mse_span": y.max() / y.min(),
                  "med_span": max(m.values()) / min(m.values()), "f": f, "bar_span": hi / lo,
                  "p43_mse": P[(proc, D)] if arm == "ftT" else None}
            print("MSECELL " + json.dumps(fc))
            facts.append(fc)
        panels.append({"label": lab[proc], "yscale": "log", "ylabel": s.YLAB["mse_ln"],   # D_train in the caption
                       "xticks": [1, 5, 9], "xticklabels": [SHORT[a] for a in AR]})
    arms = {f"p{sd}": {"label": l, "color": c, "marker": m, "line": ""} for sd, (l, c, m) in SEED_STYLE.items()}
    arms.update({f"q{sd}": {"label": l + ", seed-43 parent" if sd == 42 else None, "color": c, "marker": m, "line": "",
                            "open": True} for sd, (l, c, m) in SEED_STYLE.items()})
    arms["q42"]["label"] = "open: tree, parent pretrained\nwith seed 43"
    arms["range"] = {"label": "seeds' median, [min, max]", "color": "black", "marker": "_", "line": ""}
    arms["bar"] = {"label": "3-seed range $\\times$ parent-seed factor", "color": "grey", "marker": "_", "line": ""}
    spec = {"kind": "panels", "out": os.path.join(OUT, "tll_mse_bars"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "xlabel": "", "yscale": "linear",
            "legend": "upper left", "legend_panel": 0, "panel_loc": "lower left", "room": True, "ncol": 2}
    def g(proc, D, arm):
        return next(c for c in facts if (c["proc"], c["D"], c["arm"]) == (proc, D, arm))
    fx = "; ".join(f"{PLAIN[p]} at D_train = {D}: tree+1L+2L seeds span {g(p, D, 'ftTLL')['mse_span']:.0f}x in MSE "
                   f"and {g(p, D, 'ftTLL')['med_span']:.1f}x in the median of |ln(|M|^2_pred/|M|^2_true)|, f = "
                   f"{g(p, D, 'ftTLL')['f']:.1f}, drawn bar {g(p, D, 'ftTLL')['bar_span']:.0f}x"
                   for p, D in MSE_CELLS)
    cap = ("MSE(ln|M|^2) = mean over KIT's bulk test events of (ln|M|^2_pred - ln|M|^2_true)^2 for each seed of each "
           "arm (filled markers \"seed 42\", \"seed 43\", \"seed 44\": three trainings at the search's best "
           "hyperparameters, every seed on the same D_train events), against the arm. \"open: tree, parent pretrained with seed 43\": "
           "open markers in the seeds' colours on the tree arm = the same three fine-tunes from a tree parent "
           "pretrained with seed 43 instead of 42 (the filled tree markers use the parent pretrained with seed 42). \"seeds' median, [min, max]\" = the filled seeds' median and range; "
           "\"3-seed range x parent-seed factor\" = the point and bar the MSE figure against D_train draws: the "
           "filled seeds' median, with their [min, max] divided (lower end) and multiplied (upper end) by the parent-seed factor f = (3-seed median of the open markers)/(3-seed median of the tree "
           "arm's filled markers), inverted when below 1, applied to both fine-tuned arms. Left: q q~ -> t t~ at "
           "D_train = 2000; right: g g -> t t~ at D_train = 316. Arms: \"scratch\" = trained on the target's two-loop "
           "events only; \"tree\" = fine-tuned from a model pretrained on 22 tree-level datasets; \"tree+1L+2L\" = "
           "fine-tuned from a model pretrained on those, 7 one-loop datasets and the other three KIT two-loop sets. "
           + fx + ".")
    s._draw(spec, spec["out"], cap)

    recs, panels, ev = [], [], []
    for i, (proc, D) in enumerate(MSE_CELLS):
        grp = h5py.File(os.path.join(D2L, f"{s.STEM[proc]}.h5"), "r")["bulk_test"]["bulk"]
        R = grp["ratio_to_born"][:]
        kv = s.kin_vars(proc, grp, np.arange(R.size))
        for sd, d in sorted(Cd[(proc, "ftTLL", D)].items()):
            rw, e = _se(z, d, R)
            o = np.argsort(e)[::-1]
            k = max(1, e.size // 100)
            ev.append({"proc": proc, "D": D, "seed": sd, "n": int(e.size), "mse": float(e.mean()),
                       "top1pct_share": float(e[o[:k]].sum() / e.sum()),
                       "top_beta": [float(kv[0][1][r]) for r in rw[o[:k]]],
                       "top_cos": [float(kv[1][1][r]) for r in rw[o[:k]]],
                       # the lowest test beta line (below bulk_train's window, read from the file), as the caption names it
                       "beta_lo": float(kv[0][1].min()), "share_beta_lo": float(e[kv[0][1][rw] == kv[0][1].min()].sum() / e.sum())})
            print("MSEEV " + json.dumps(ev[-1]))
            for j in range(2):
                recs += [{"panel": 2 * i + j, "arm": f"e{sd}", "x": float(kv[j][1][r]), "y": float(max(y, 1e-12))}
                         for r, y in zip(rw, e)]
        for j in range(2):
            panels.append({"label": lab[proc], "yscale": "log", "xlabel": kv[j][0],
                           "ylabel": r"$(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2$"})
    # per process: its lowest test beta line and its training window's lowest beta, the first checked below the second
    btr = {p: float(h5py.File(os.path.join(D2L, f"{s.STEM[p]}.h5"), "r")["bulk_train"]["bulk"]["singular_var"][:].min())
           for p, _ in MSE_CELLS}
    blo = {e["proc"]: e["beta_lo"] for e in ev}
    for p in btr:
        assert blo[p] < btr[p], f"{p}: the lowest test beta {blo[p]:g} is inside the training window (from {btr[p]:.4g})"
    nz = sum(1 for r in recs if r["y"] == 1e-12) // 2   # each event is in two panels
    arms = {f"e{sd}": {"label": l, "color": c, "marker": m, "line": "", "open": True, "alpha": 0.5}
            for sd, (l, c, m) in SEED_STYLE.items()}
    spec = {"kind": "panels", "out": os.path.join(OUT, "tll_mse_events"), "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "yscale": "linear",
            "legend": "upper left", "legend_panel": 2, "panel_loc": "upper right", "room": True}
    fx = "; ".join(f"{PLAIN[e['proc']]} seed {e['seed']}: MSE {e['mse']:.2g}, the largest 1% of events carry "
                   f"{100 * e['top1pct_share']:.0f}% of it, the beta = {e['beta_lo']:g} events {100 * e['share_beta_lo']:.0f}%"
                   for e in ev)
    cap = ("Per-event squared error (ln|M|^2_pred - ln|M|^2_true)^2 over KIT's bulk test events for the three seeds "
           "(\"seed 42\", \"seed 43\", \"seed 44\", open markers) of the arm fine-tuned from the tree + 1- + 2-loop "
           "parent (pretrained on 22 tree-level datasets, 7 one-loop datasets and the other three KIT two-loop sets), "
           "against beta = sqrt(1-4m_t^2/s) (left) and cos theta, the top scattering angle in the partonic centre-of-"
           "mass frame (right). Top row: q q~ -> t t~ at D_train = 2000; bottom row: g g -> t t~ at D_train = 316. "
           + " ".join(f"{PLAIN[p]}: its beta = {blo[p]:g} test events lie below every training event's beta "
                      f"(bulk_train from {btr[p]:.4g})." for p, _ in MSE_CELLS) +
           " The mean of each seed's points is its MSE(ln|M|^2). %d events with a squared error below 1e-12 are drawn at 1e-12. " % nz
           + fx + ".")
    s._draw(spec, spec["out"], cap)


if __name__ == "__main__":
    {"collect": collect, "report": report, "rows": rows, "figs": figs, "bs": bs, "spread": spread, "tll": tll, "mse": mse}[sys.argv[1]]()
