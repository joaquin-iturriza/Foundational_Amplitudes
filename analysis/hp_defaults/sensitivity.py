"""How much each hyperparameter moved the loss inside a search (Joaquin, 2026-12-01: "some measure of how much the hp
mattered to the loss"), on the trials we have, no new runs.

Per search and swept HP, over its trials with a val_loss_no_reg trained to at least 0.9 of the search's longest
trial's steps (searches with at least MIN_TRIALS of them; the
2026-09 harvest carries only the DyHPO objective of its best trial and is not used):
  spread  max over min of the median val_loss_no_reg of the trials in each tercile of the HP's value (EMA on/off: of the
          trials with it off and with it on; EMA decay: the trials with EMA on). 1 = the HP did not move the loss.
  band    the share of the HP's search window (log10 units for a log-scaled HP) spanned by the trials within the seed
          spread of the best (lr_figs.SEED); EMA on/off: 1 when both values sit in it, else 0.5.
For every HP but lr the loss is first divided by the search's own quadratic fit of log10 loss in log10 of the effective lr (lr times the fine-tune lr scale) (least
squares over its trials), so the lr each trial drew does not count as the HP's move; lr and the lr scale read the raw loss.
The trials' own median |ln(|M|^2_pred/|M|^2_true)| is not recorded per trial, so both read val_loss_no_reg.
A guided search's trials co-vary in every HP, so a spread holds the other HPs' moves too (an upper bound on the HP's own).
Figure figs/hp_sensitivity: per setting, one row per HP, each search's spread, the median per HP, the seed spread as the
floor. Table data/sensitivity.json.
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np

import lr_figs as L

ps = L.ps
HERE = os.path.dirname(os.path.abspath(__file__))
MIN_TRIALS = 9   # three per tercile
HPS = [("training.lr", "lr"), ("fine_tune.lr_scale", "fine-tune lr scale"),
       ("training.cosanneal_warmup_frac", "warm-up fraction"), ("training.cosanneal_eta_min", "final lr floor"),
       ("training.regularization_lambda", "L2 weight"), ("training.muon_weight_decay", "Muon weight decay"),
       ("ema", "EMA on or off"), ("training.ema_decay", "EMA decay"), ("fine_tune.layer_decay", "layer-wise lr decay")]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def one(x, sp, trials):
    """(spread, band) of HP `sp` in one search, None when too few trials carry it."""
    k = sp["name"]
    if k == "training.ema_decay":
        trials = [t for t in trials if str(t["hp"].get("ema")).lower() == "true"]
    if k == "ema":
        g = defaultdict(list)
        for t in trials:
            g[str(t["hp"].get(k)).lower()].append(t["val_loss"])
        if set(g) != {"true", "false"} or min(len(v) for v in g.values()) < 3:
            return None
        meds = [np.median(v) for v in g.values()]
        best = min(t["val_loss"] for t in trials)
        inband = {str(t["hp"].get(k)).lower() for t in trials if t["val_loss"] <= L.SEED * best}
        return max(meds) / min(meds), len(inband) / 2
    pts = [(num(t["hp"].get(k)), t["val_loss"]) for t in trials]
    pts = sorted(p for p in pts if p[0] is not None and (p[0] > 0 or "log" not in sp.get("type", "")))
    if len(pts) < MIN_TRIALS:
        return None
    meds = [np.median([v for _, v in c]) for c in np.array_split(np.array(pts), 3)]
    f = (lambda v: math.log10(v)) if "log" in sp.get("type", "") else (lambda v: v)
    lo, hi = num(sp.get("low")), num(sp.get("high"))
    best = min(v for _, v in pts)
    near = [f(h) for h, v in pts if v <= L.SEED * best]
    band = (max(near) - min(near)) / (f(hi) - f(lo)) if lo is not None and hi is not None and f(hi) > f(lo) else None
    return max(meds) / min(meds), band


def table():
    inv = json.load(open(os.path.join(HERE, "data", "inventory.json")))
    out = []
    for x in inv:
        trials = [t for t in x["trials"] if t.get("val_from") == "val_loss_no_reg" and t.get("hp")
                  and t.get("val_loss") is not None and math.isfinite(t["val_loss"]) and t["val_loss"] > 0]
        # only the trials trained to the search's full budget: a multi-fidelity search stops most trials early, and
        # their higher loss is the budget's, not the HP's
        tmax = max((t.get("t_steps") or 0) for t in trials) if trials else 0
        trials = [t for t in trials if (t.get("t_steps") or 0) >= 0.9 * tmax]
        if x["setting"] is None or len(trials) < MIN_TRIALS:
            continue
        lrs = [L.eff_lr(x, t["hp"]) for t in trials]   # the effective lr: lr x the fine-tune lr scale
        detr = None
        if all(v and v > 0 for v in lrs) and len({round(v, 12) for v in lrs}) >= 3:
            c = np.polyfit(np.log10(lrs), np.log10([t["val_loss"] for t in trials]), 2)
            detr = [dict(t, val_loss=t["val_loss"] / 10 ** np.polyval(c, math.log10(v))) for t, v in zip(trials, lrs)]
        for sp in x["space"]:
            if sp["name"] not in dict(HPS):
                continue
            r = one(x, sp, trials if sp["name"] in ("training.lr", "fine_tune.lr_scale") or detr is None else detr)
            if r:
                out.append({"sweep": x["sweep"], "setting": x["setting"], "setup": L.setup(x) or x["setup"],
                            "hp": sp["name"], "lr_removed": detr is not None and sp["name"] not in ("training.lr", "fine_tune.lr_scale"), "n_trials": len(trials), "spread": float(r[0]),
                            "band": None if r[1] is None else float(r[1])})
    return out


def draw(rows):
    fig, cells = ps.figure(1, 3)
    names = [n for k, n in HPS if any(r["hp"] == k for r in rows)]
    keys = [k for k, n in HPS if n in names]
    rng = np.random.default_rng(0)
    for ax, (st, title) in zip(cells, L.SETTINGS):
        for i, k in enumerate(keys):
            rs = [r for r in rows if r["setting"] == st and r["hp"] == k]
            for su, (c, m) in L.SETUPS.items():
                v = [r["spread"] for r in rs if r["setup"] == su]
                if v:
                    ax.scatter(v, i + rng.uniform(-0.25, 0.25, len(v)), marker=m, color=c, alpha=0.5, s=12)
            if rs:
                ax.plot([np.median([r["spread"] for r in rs])] * 2, [i - 0.35, i + 0.35], color="k", lw=2)
        ax.axvline(L.SEED, color=ps.C.grey, ls="--")
        ax.set_xscale("log")
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlabel({"pretraining": "loss spread, pretraining", "scratch": "loss spread, from scratch",
                       "fine-tune": "loss spread, fine-tuned"}[st])
    present = {r["setup"] for r in rows}
    for su, (c, m) in L.SETUPS.items():
        if su in present:
            cells[0].scatter([], [], marker=m, color=c, label=su)
    cells[0].plot([], [], color="k", lw=2, label="median")
    cells[0].plot([], [], color=ps.C.grey, ls="--", label="seed spread")
    L.place_legend(fig, cells)
    return ps.save(fig, os.path.join(L.FIGS, "hp_sensitivity"))


def main():
    rows = table()
    summ = {}
    for st, _ in L.SETTINGS:
        for k, n in HPS:
            rs = [r for r in rows if r["setting"] == st and r["hp"] == k]
            if rs:
                s, b = [r["spread"] for r in rs], [r["band"] for r in rs if r["band"] is not None]
                summ[f"{st} | {n}"] = {"n_searches": len(rs), "spread_median": float(np.median(s)),
                                       "spread_q25_q75": [float(q) for q in np.percentile(s, [25, 75])],
                                       "share_below_seed": float(np.mean(np.array(s) <= L.SEED)),
                                       "band_median": float(np.median(b)) if b else None}
    json.dump({"seed_factor": L.SEED, "min_trials": MIN_TRIALS, "summary": summ, "searches": rows},
              open(os.path.join(HERE, "data", "sensitivity.json"), "w"), indent=1)
    for k, v in summ.items():
        print(f"{k:45s} n={v['n_searches']:4d} spread {v['spread_median']:.3f} below seed {v['share_below_seed']:.2f} band {v['band_median']}")
    draw(rows)


if __name__ == "__main__":
    main()
