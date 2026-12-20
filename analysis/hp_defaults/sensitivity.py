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
  mattered  the spread exceeds the 95th percentile of the same spread over N_NULL shuffles of the losses among the
          search's trials (the spread an HP without effect shows at that trial count and scatter); per HP and setting
          the count of searches where it mattered is tested against the 0.05 an HP without effect gives (one-sided
          binomial, p < 0.05 after Holm over every HP and setting tested: the HP moves the loss in that setting); lr is the check that the test sees a real
          effect; the share of searches is how often; the seed spread is a drawn reference.
  failures  trials that crashed or blew up (DyHPO's imputed penalty, no loss) at full budget, binned like the trials:
          the failure share per tercile (an HP that makes runs blow up mattered; they are counted, never dropped).
Prior (docs/results.tex, catalog_v2 census, analysis/catalog_v2/solo_b1k_inspect.py): within-sweep variance of the loss
explained per HP at batch 1024, lr 34%, warm-up 3%, EMA 1%, L2 0.2%, final lr floor 0.1%; the tercile spread reads the
same question in loss-ratio units, per search and setting, on every search we have.
A guided search's trials co-vary in every HP, so a spread holds the other HPs' moves too (an upper bound on the HP's own).
Figure figs/hp_sensitivity: per setting, one row per HP, each search's spread (filled beyond its shuffle null, hollow
within it), the median per HP, the seed spread drawn as a reference. Table data/sensitivity.json.
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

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


N_NULL = 200   # permutations per search and HP
RNG = np.random.default_rng(0)


def groups(k, hs):
    """Group index of each HP value: EMA on/off its two values, else the value's tercile (sorted, equal counts)."""
    if k == "ema":
        return np.array([1 if h == "true" else 0 for h in hs])
    g = np.empty(len(hs), int)
    for n, idx in enumerate(np.array_split(np.argsort(hs, kind="stable"), 3)):
        g[idx] = n
    return g


def spread(g, v):
    meds = [np.median(v[g == n]) for n in np.unique(g)]
    return max(meds) / min(meds)


def one(x, sp, trials, failed):
    """(spread, its permutation null's 95th percentile, band, failure share per group) of HP `sp` in one search, None
    when too few trials carry it."""
    k = sp["name"]
    if k == "training.ema_decay":
        trials = [t for t in trials if str(t["hp"].get("ema")).lower() == "true"]
        failed = [t for t in failed if str(t["hp"].get("ema")).lower() == "true"]
    log = "log" in sp.get("type", "")
    val = (lambda h: str(h).lower() if str(h).lower() in ("true", "false") else None) if k == "ema" else \
        (lambda h: num(h) if num(h) is not None and (num(h) > 0 or not log) else None)
    ok = [(val(t["hp"].get(k)), t["val_loss"]) for t in trials if val(t["hp"].get(k)) is not None]
    bad = [val(t["hp"].get(k)) for t in failed if val(t["hp"].get(k)) is not None]
    if len(ok) < MIN_TRIALS:
        return None
    hs, v = [h for h, _ in ok], np.array([l for _, l in ok])
    g = groups(k, hs)
    if len(np.unique(g)) < 2 or min(np.bincount(g)) < 3:
        return None
    s = spread(g, v)
    null = np.percentile([spread(g, RNG.permutation(v)) for _ in range(N_NULL)], 95)
    # failed trials (no loss) binned with the same groups: EMA by value, else by the tercile edges of the full-budget trials
    if k == "ema":
        gb = groups(k, bad)
    else:
        edges = [max(h for h, n in zip(hs, g) if n == m) for m in (0, 1)]
        gb = np.searchsorted(edges, bad, side="left") if bad else np.array([], int)
    fail = [float(np.sum(gb == m) / (np.sum(gb == m) + np.sum(g == m))) for m in np.unique(g)]
    best = v.min()
    if k == "ema":
        band = len({h for h, l in ok if l <= L.SEED * best}) / 2
    else:
        f = (lambda q: math.log10(q)) if log else (lambda q: q)
        lo, hi = num(sp.get("low")), num(sp.get("high"))
        near = [f(h) for h, l in ok if l <= L.SEED * best]
        band = (max(near) - min(near)) / (f(hi) - f(lo)) if lo is not None and hi is not None and f(hi) > f(lo) else None
    return s, float(null), band, fail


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
        failed = [t for t in x["trials"] if t.get("val_from") == "penalty" and t.get("hp")
                  and (t.get("t_steps") or 0) >= 0.9 * tmax]   # a trial that crashed or blew up: its HP values, no loss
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
            raw = sp["name"] in ("training.lr", "fine_tune.lr_scale") or detr is None
            r = one(x, sp, trials if raw else detr, failed)
            if r:
                out.append({"sweep": x["sweep"], "setting": x["setting"], "setup": L.setup(x) or x["setup"],
                            "hp": sp["name"], "lr_removed": not raw, "n_trials": len(trials), "n_failed": len(failed),
                            "spread": float(r[0]), "null95": r[1], "mattered": bool(r[0] > r[1]),
                            "band": None if r[2] is None else float(r[2]), "fail_share_by_group": r[3]})
    return out


def draw(rows):
    fig, cells = ps.figure(1, 3)
    names = [n for k, n in HPS if any(r["hp"] == k for r in rows)]
    keys = [k for k, n in HPS if n in names]
    rng = np.random.default_rng(0)
    for ax, (st, title) in zip(cells, L.SETTINGS):
        kst = [k for k in keys if any(r["setting"] == st and r["hp"] == k for r in rows)]   # the HPs this setting searched
        for i, k in enumerate(kst):
            rs = [r for r in rows if r["setting"] == st and r["hp"] == k]
            for su, (c, m) in L.SETUPS.items():
                for hit in (True, False):   # filled: beyond the search's own shuffle null; hollow: within it
                    v = [r["spread"] for r in rs if r["setup"] == su and r["mattered"] == hit]
                    if v:
                        ax.scatter(v, i + rng.uniform(-0.25, 0.25, len(v)), marker=m, s=12, alpha=0.6,
                                   zorder=2 if su.endswith("random") else 3,   # the grey random-search points under the setups
                                   facecolors=c if hit else "none", edgecolors=c)
            if rs:
                ax.plot([np.median([r["spread"] for r in rs])] * 2, [i - 0.35, i + 0.35], color="k", lw=2)
        ax.axvline(L.SEED, color=ps.C.grey, ls="--")
        ax.set_xscale("log")
        ax.set_yticks(range(len(kst))); ax.set_yticklabels([n for k, n in HPS if k in kst])
        ax.set_ylim(-0.6, len(kst) - 0.4)
        ax.set_xlabel(r"$\max_k \tilde{L}_k / \min_k \tilde{L}_k$")   # L~_k: median val_loss_no_reg of tercile k
        # the setting in a corner its rows leave empty (pretraining's top holds the legend)
        ps.process_label(ax, {"pretraining": "pretraining", "scratch": "from scratch", "fine-tune": "fine-tuned"}[st],
                         loc="lower right" if st == "pretraining" else "upper right")
    present = {r["setup"] for r in rows}
    for su, (c, m) in L.SETUPS.items():
        if su in present:
            cells[0].scatter([], [], marker=m, color=c, label=su)
    cells[0].scatter([], [], marker="o", facecolors="none", edgecolors=ps.C.grey, label="within shuffle noise")
    cells[0].plot([], [], color="k", lw=2, label="median")
    cells[0].plot([], [], color=ps.C.grey, ls="--", label="seed spread")
    L.place_legend(fig, cells)
    return ps.save(fig, os.path.join(L.FIGS, "hp_sensitivity"))


def main():
    L.guard("sensitivity.json")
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
                                       "share_mattered": float(np.mean([r["mattered"] for r in rs])),
                                       # an HP without effect beats its 95% shuffle null in 0.05 of searches: one-sided
                                       # binomial test of the count against that rate
                                       "p_binomial": float(binomtest(sum(r["mattered"] for r in rs), len(rs), 0.05,
                                                                     alternative="greater").pvalue),
                                       "fail_gap_median": float(np.median([max(r["fail_share_by_group"]) -
                                                                           min(r["fail_share_by_group"]) for r in rs])),
                                       "n_with_failures": sum(r["n_failed"] > 0 for r in rs),
                                       "band_median": float(np.median(b)) if b else None}
    # Holm over the HP x setting tests: one family, the question "which HPs move the loss"
    ks = sorted(summ, key=lambda k: summ[k]["p_binomial"])
    passing = True
    for i, k in enumerate(ks):
        passing = passing and summ[k]["p_binomial"] < 0.05 / (len(ks) - i)
        summ[k]["moves_loss_holm"] = passing
    json.dump({"seed_factor": L.SEED, "min_trials": MIN_TRIALS, "summary": summ, "searches": rows},
              open(os.path.join(HERE, "data", "sensitivity.json"), "w"), indent=1)
    for k, v in summ.items():
        print(f"{k:40s} n={v['n_searches']:4d} spread {v['spread_median']:.3f} mattered {v['share_mattered']:.2f} "
              f"p {v['p_binomial']:.1e} below seed {v['share_below_seed']:.2f} fail gap {v['fail_gap_median']:.2f} ({v['n_with_failures']}) band {v['band_median']}")
    draw(rows)


if __name__ == "__main__":
    main()
