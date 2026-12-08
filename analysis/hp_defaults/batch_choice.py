#!/usr/bin/env python3
"""Which batch size wins in the searches that searched it (plan entry hp_defaults; Joaquin 2026-12-08: "how do the BS
optimizations we sent actually do, can we say anything at the moment?").

Rows: every finished search of data/inventory.json (collect.py) whose search space holds training.batchsize as a set of
choices (a drive.py search is finished once its driver marked it done; a site search once it holds as many observed
trials as its dyhpo.n_trials, default 8). Per search: the batch choices offered, the trials observed at each (a
val_loss_no_reg) and the failed ones (drive.py trials that ended with no loss), the batch of the best trial (lowest
val_loss_no_reg), its training steps t (one per search, single fidelity) and epochs t * B_eff / D_train, with
B_eff = min(B, D_train / 2) (the loader's clamp, experiment.py _init_dataloader) and D_train the training events.

Answers: (a) coverage: the share of searches that observed every offered batch at least once; (b) per setting and
(D_train, t) cell: how often each rank of the offered batches wins (rank 0 = the smallest); (c) batch or epochs: the
least squares of log10 B* on log10 D_train and log10 t per setting (a fixed number of epochs is B* ~ D_train / t,
slopes +1 and -1; a fixed batch is slopes 0), 95 % bootstrap over searches. A winner at a fixed rank of a set that
scales with D_train (B = min(16384, D_train/2) and B/4, B/16, B/64) already gives slope +1 in D_train below 32768
events, so only t and D_train above 32768 separate the two readings.

    python analysis/hp_defaults/batch_choice.py   ->  data/batch_choice.json, data/batch_choice_spec.json, data/batch_choice_epochs_spec.json
    python tools/plot.py analysis/hp_defaults/data/batch_choice_spec.json
"""
import json, math, os, re
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")


def num(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def choices(space):
    e = next(e for e in space if e.get("name") == "training.batchsize")
    return sorted({int(float(c)) for c in e["choices"]}) if e.get("choices") else None   # an int_log range has no set


def driver(name):
    f = os.path.join(ROOT, "sweeps_local", name, "driver_state.json")
    return json.load(open(f)) if os.path.exists(f) else None


def family(name):
    return re.sub(r"_(n|d)\d+.*$", "", name)


def rows():
    inv = json.load(open(os.path.join(DATA, "inventory.json")))
    out, skipped = [], Counter()
    for r in inv:
        if "training.batchsize" not in (r.get("swept") or []):
            continue
        ch = choices(r["space"])
        bof = lambda t: int(float((t.get("hp") or {}).get("training.batchsize")))
        st = driver(r["sweep"])
        if st is not None:
            done = bool(st.get("done_marked"))
            failed = Counter(bof(t) for t in st["trials"].values()
                             if num(t.get("val_loss")) is None and (t.get("hp") or {}).get("training.batchsize")
                             and t.get("finished"))
        else:
            done = len(r["trials"]) >= int(((r.get("cfg") or {}).get("dyhpo") or {}).get("n_trials", 8))
            failed = Counter()
        real = [t for t in r["trials"] if t.get("val_from") == "val_loss_no_reg" and (t.get("hp") or {}).get("training.batchsize")]
        why = ("unfinished" if not done else "no trial with a loss" if not real else "batch range, no choice set"
               if ch is None else "no D_train or steps" if not (r.get("D_total") and r.get("t_steps")) else None)
        if why:
            skipped[why] += 1
            continue
        D, t = r["D_total"], r["t_steps"]
        tried = Counter(bof(x) for x in real)
        best = min(real, key=lambda x: x["val_loss"])
        Bs = bof(best)
        beff = lambda B: min(B, D / 2)
        others = [x["val_loss"] for x in real if bof(x) != Bs]
        out.append({
            "sweep": r["sweep"], "family": family(r["sweep"]), "setting": r["setting"], "D_train": D, "t_steps": t,
            "choices": ch, "tried": {str(b): tried.get(b, 0) for b in ch}, "failed": {str(b): failed.get(b, 0) for b in ch},
            "n_trials": len(real), "best_batch": Bs, "best_rank": ch.index(Bs),
            "best_epochs": t * beff(Bs) / D, "epochs": {str(b): t * beff(b) / D for b in ch},
            "covered": all(tried.get(b, 0) > 0 for b in ch),
            "smallest_wins": Bs == ch[0], "largest_wins": Bs == ch[-1],
            # val_loss_no_reg of the best trial at another batch minus the best (HETEROSC losses can be negative)
            "margin": (min(others) - best["val_loss"]) if others else None,
        })
    return out, skipped


def fit(p):
    x = np.array([[1, math.log10(r["D_train"]), math.log10(r["t_steps"])] for r in p])
    y = np.array([math.log10(r["best_batch"]) for r in p])
    if len(p) < 5 or len(set(x[:, 2])) < 2:
        return None
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(p), len(p))
        if len(set(x[i, 2])) > 1:
            boot.append(np.linalg.lstsq(x[i], y[i], rcond=None)[0])
    boot = np.array(boot)
    return {"coef": [float(c) for c in coef],
            "ci95": [[float(np.quantile(boot[:, j], q)) for q in (0.025, 0.975)] for j in range(3)]}


def null_test(p, n_sim=20000):
    """Wins of the smallest offered batch against the null that the best trial is any trial of its search (the
    smallest then wins with its share of the search's trials): the expected count and the one-sided p."""
    rng = np.random.default_rng(0)
    w = np.array([r["tried"][str(r["choices"][0])] / r["n_trials"] for r in p])
    sims = (rng.random((n_sim, len(p))) < w).sum(1)
    obs = sum(r["smallest_wins"] for r in p)
    return {"observed": int(obs), "expected": float(w.sum()), "p_one_sided": float((sims >= obs).mean())}


def twins(R):
    """Searches run twice on the same process, arm and D_train at 8000 and 16000 steps (names <x>16k<y> and <x><y>):
    fixed epochs predicts B*(16000) = B*(8000)/2 (log10 ratio -0.30), a fixed batch predicts 0."""
    by = {r["sweep"]: r for r in R}
    pr = [(by[r["sweep"].replace("16k", "")], r) for r in R if "16k" in r["sweep"] and r["sweep"].replace("16k", "") in by]
    lr = np.array([math.log10(b["best_batch"] / a["best_batch"]) for a, b in pr])
    rng = np.random.default_rng(0)
    bm = [rng.choice(lr, len(lr)).mean() for _ in range(5000)]
    return {"n": len(pr), "same_winner": int((lr == 0).sum()), "factor_ge_16": int((abs(lr) >= math.log10(16) - 1e-9).sum()),
            "log10_ratio_mean": float(lr.mean()), "log10_ratio_mean_ci95": [float(np.quantile(bm, q)) for q in (0.025, 0.975)],
            "log10_ratio_median": float(np.median(lr)),
            "pairs": [[a["sweep"], a["best_batch"], b["best_batch"]] for a, b in pr]}


def summary(R):
    s = {"n": len(R), "by_setting": {}}
    for st in sorted({r["setting"] for r in R}):
        p = [r for r in R if r["setting"] == st]
        cells = defaultdict(list)
        for r in p:
            cells[(r["D_train"], r["t_steps"])].append(r)
        cell_out = []
        for (D, t), q in sorted(cells.items()):
            rk = Counter(r["best_rank"] for r in q)
            cell_out.append({"D_train": D, "t_steps": t, "n": len(q), "rank_counts": dict(sorted(rk.items())),
                             "modal_rank_share": rk.most_common(1)[0][1] / len(q), "smallest_share": rk.get(0, 0) / len(q),
                             "covered_share": sum(r["covered"] for r in q) / len(q),
                             "best_epochs_median": float(np.median([r["best_epochs"] for r in q]))})
        ep = [r["best_epochs"] for r in p]
        s["by_setting"][st] = {
            "n": len(p), "covered_share": sum(r["covered"] for r in p) / len(p),
            "smallest_wins_share": sum(r["smallest_wins"] for r in p) / len(p),
            "largest_wins_share": sum(r["largest_wins"] for r in p) / len(p),
            "rank_counts": dict(sorted(Counter(r["best_rank"] for r in p).items())),
            "n_choices": dict(Counter(len(r["choices"]) for r in p)),
            "trials_median": float(np.median([r["n_trials"] for r in p])),
            "untried_choice_share": float(np.mean([v == 0 for r in p for v in r["tried"].values()])),
            "best_epochs_median": float(np.median(ep)), "best_epochs_q16_84": [float(np.quantile(ep, q)) for q in (0.16, 0.84)],
            "fit_log10B_on_1_log10D_log10t": fit(p),
            # how far DyHPO concentrated a search on one batch: the most-tried batch's share of its trials
            "top_batch_trial_share_median": float(np.median([max(r["tried"].values()) / r["n_trials"] for r in p])),
            "smallest_wins_vs_null": null_test(p), "n_D_over_32768": sum(r["D_train"] > 32768 for r in p),
            "cells": cell_out,
        }
    return s


AREA = 260   # marker area (pt^2) of a share of 1
SETTING_LABEL = {"scratch": "from scratch", "fine-tune": "fine-tuned"}
SETTING_C = {"scratch": "orange", "fine-tune": "green"}
STEPS = [("short", r"$t\leq 8000$"), ("long", r"$t=16000$")]   # t <= 8000: one step count per D_train


def tgroup(t):
    return "long" if t >= 16000 else "short"


def spec(R):
    """Grid read across: rows from scratch / fine-tuned, columns t <= 8000 / t = 16000 (at one D_train a column holds
    one step count). Per (D_train, t) cell and offered batch B: a grey ring of area the share of the cell's trials run at
    B (what B would win if the best trial were any trial) and a disk of area the share of the cell's searches whose best
    trial ran at B."""
    sets = [st for st in ("scratch", "fine-tune") if any(r["setting"] == st for r in R)]
    recs, panels = [], []
    for st in sets:
        for g, glab in STEPS:
            i = len(panels)
            panels.append({"label": f"{SETTING_LABEL[st]}, {glab}"})
            cells = defaultdict(list)
            for r in R:
                if r["setting"] == st and tgroup(r["t_steps"]) == g:
                    cells[(r["D_train"], r["t_steps"])].append(r)
            for (D, t), q in cells.items():
                n_tr = sum(sum(r["tried"].values()) for r in q)
                for B in sorted({B for r in q for B in r["choices"]}):
                    tr = sum(r["tried"].get(str(B), 0) for r in q)
                    won = sum(r["best_batch"] == B for r in q)
                    recs.append({"panel": i, "x": D, "y": B, "s": AREA * tr / n_tr, "open": True, "color": "black"})
                    if won:
                        recs.append({"panel": i, "x": D, "y": B, "s": AREA * won / len(q), "color": SETTING_C[st]})
    return {
        "kind": "bubble", "out": "analysis/hp_defaults/figs/batch_choice", "ncols": 2,
        "panels": panels, "records": recs,
        "xlabel": r"$D_{\rm train}$", "ylabel": r"$B$", "xscale": "log", "yscale": "log",
        "xlim": [60, 1.6e5], "ylim": [5, 4e4], "panel_loc": "lower right", "legend_panel": 1,
        "keys": [{"label": "trial share 1/2", "s": AREA / 2, "open": True, "color": "black"},
                 {"label": "win share 1/2", "s": AREA / 2}],
        "legend": "upper left",
    }


def spec_epochs(R):
    """The winners' epochs t B/D_train against D_train: per setting and step group, the median over searches and its
    16-84 % range, the arms dodged by 5 % in D_train so the bars do not cover each other."""
    recs, arms = [], {"offered": {"label": "offered $t\\,B/D_{\\rm train}$", "color": "#d0d0d0", "marker": None, "line": "", "lw": 7}}
    seen = set()
    for r in R:   # the range of epochs the offered batches give, one bar per (D_train, t), behind the medians
        k = (r["D_train"], r["t_steps"])
        if k in seen:
            continue
        seen.add(k)
        e = sorted(r["epochs"].values())
        m = math.sqrt(e[0] * e[-1])
        dx = 10 ** (0.03 * (1 if tgroup(r["t_steps"]) == "long" else -1)) if r["D_train"] in (3162.0, 10000.0) else 1
        recs.append({"arm": "offered", "x": r["D_train"] * dx, "y": m, "yerr": [m - e[0], e[-1] - m]})
    for j, st in enumerate(("scratch", "fine-tune")):
        for k, (g, glab) in enumerate(STEPS):
            arm = f"{st}_{g}"
            arms[arm] = {"label": f"{SETTING_LABEL[st]}, {glab}", "color": SETTING_C[st], "marker": "os"[k],
                         "open": k == 1, "line": "", "dx": 10 ** (0.02 * (2 * j + k - 1.5))}
            cells = defaultdict(list)
            for r in R:
                if r["setting"] == st and tgroup(r["t_steps"]) == g:
                    cells[r["D_train"]].append(r["best_epochs"])
            for D, e in sorted(cells.items()):
                m, lo, hi = (float(np.quantile(e, q)) for q in (0.5, 0.16, 0.84))
                recs.append({"arm": arm, "x": D, "y": m, "yerr": [m - lo, hi - m]})
    return {"kind": "metric", "out": "analysis/hp_defaults/figs/batch_choice_epochs", "records": recs, "arms": arms,
            "xlabel": r"$D_{\rm train}$", "ylabel": r"$t\,B^*/D_{\rm train}$", "xscale": "log", "yscale": "log",
            "legend": "upper left", "room": True}


def main():
    R, skipped = rows()
    s = summary(R)
    s["skipped"] = dict(skipped)
    s["twins_8000_16000"] = twins(R)
    json.dump({"summary": s, "searches": R}, open(os.path.join(DATA, "batch_choice.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in s.items() if k != "by_setting"}, default=str)[:1500])
    for st, v in s["by_setting"].items():
        print(st, json.dumps({k: x for k, x in v.items() if k != "cells"}))
        for c in v["cells"]:
            print("   ", json.dumps(c))
    json.dump(spec(R), open(os.path.join(DATA, "batch_choice_spec.json"), "w"), indent=1)
    json.dump(spec_epochs(R), open(os.path.join(DATA, "batch_choice_epochs_spec.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
