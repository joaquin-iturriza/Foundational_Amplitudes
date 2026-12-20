#!/usr/bin/env python3
"""Best learning rate of every search against training steps and against D_train (plan entry hp_defaults, design
passed 2026-11-30), per setting (pretraining on many processes, one process from scratch, fine-tune), per setup.

Reads data/inventory.json (collect.py). A search counts when its best trial's value is val_loss_no_reg (or the
2026-09 harvest's observed objective, the same quantity for those sweeps). Fine-tune lr is the effective one,
training.lr x fine_tune.lr_scale (searches with only lr_scale and no known base lr are left out of the lr axes).
Setups are never pooled: optimizer x loss x search era (random before 2026-10-10, sec:lrlaw). A best lr within 15 %
of the log window from an edge is drawn hollow and kept out of the medians.

Medians: per setup, in half-decade bins of the x axis, drawn where a bin holds >= 3 interior searches.
Outliers (data/outliers.json): per cell (setting, setup, half-decade of steps, half-decade of D_train) with >= 4
interior searches, a search whose near-optimal lr band (the lrs of its trials within SEED of its best
val_loss_no_reg) lies wholly beyond the cell's interquartile range of best lrs, by at least the cell's own spread.

    python analysis/hp_defaults/lr_figs.py
"""
import json, math, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
import plot_style as ps

FIGS = os.path.join(HERE, "figs")
# seed-to-seed spread of the best val_loss_no_reg: the larger of the two paired seed ratios of the short catalog_v3
# pretraining (analysis/catalog_v3/data/muon_pretrain.json: AdamW 0.0173/0.0155, Muon 0.00245/0.00197)
_mp = json.load(open(os.path.join(ROOT, "analysis/catalog_v3/data/muon_pretrain.json")))
SEED = max(_mp["dimensionless_seed2"]["val_loss_no_reg"] / _mp["dimensionless"]["val_loss_no_reg"],
           _mp["dimensionless_muon_seed2"]["val_loss_no_reg"] / _mp["dimensionless_muon"]["val_loss_no_reg"])

SETUPS = {   # label on the figures, colour, marker
    "AdamW, MSE, random": (ps.C.grey, "o"),
    "AdamW, cosine, MSE": (ps.C.blue, "s"),
    "AdamW, WSD, MSE": (ps.C.sky, "s"),
    "Muon, cosine, MSE": (ps.C.orange, "P"),
    "AdamW, cosine, het. loss": (ps.C.green, "D"),
    "AdamW, WSD, het. loss": (ps.C.yellow, "D"),
    "Adam, plateau, het. loss": ("#000000", "X"),
    "Muon, cosine, het. loss": (ps.C.purple, "v"),
    "Muon, WSD, het. loss": (ps.C.vermillion, "^"),
}
SETTINGS = [("pretraining", "pretraining on many processes"), ("scratch", "one process, from scratch"),
            ("fine-tune", "fine-tune of a pretrained model")]


def setup(x):
    opt = {"MuonAdamW": "Muon", "AdamW": "AdamW", "Adam": "Adam"}.get(x["optimizer"])
    loss = "het. loss" if x["loss"] == "HETEROSC" else "MSE loss" if x["loss"] in ("MSE", None) else None
    if opt is None or loss is None:
        return None
    if x["era"] in ("random search", "2026-09 harvest"):
        return "AdamW, MSE, random" if opt == "AdamW" and loss == "MSE loss" else None
    sch = {"CosineAnnealingLR": "cosine", "WSD": "WSD", "ReduceLROnPlateau": "plateau"}.get(x["scheduler"])
    lab = f"{opt}, {sch}, {loss}".replace("MSE loss", "MSE") if sch else None
    return lab if lab in SETUPS else None


def eff_lr(x, hp=None):
    hp = hp if hp is not None else x["best_hp"]
    lr = hp.get("training.lr", x["lr"])
    sc = hp.get("fine_tune.lr_scale", x["lr_scale"]) if x["setting"] == "fine-tune" else 1.0
    try:
        v = float(lr) * float(sc if sc is not None else 1.0)
    except (TypeError, ValueError):
        return None
    if x["setting"] == "fine-tune" and x["lr_key"] == "fine_tune.lr_scale" and lr is None:
        return None
    return v if v > 0 else None


def band(x):
    """(lo, hi) of the effective lrs of the trials within SEED of the best val_loss_no_reg."""
    tr = [t for t in x["trials"] if t.get("hp") and t.get("val_from") == "val_loss_no_reg"]
    if not tr:
        return None
    b = min(t["val_loss"] for t in tr)
    lrs = [eff_lr(x, t["hp"]) for t in tr if t["val_loss"] <= SEED * b]
    lrs = [v for v in lrs if v]
    return (min(lrs), max(lrs)) if lrs else None


STAMPS = os.path.join(HERE, "data", "inventory_stamps.json")


def guard(*names):
    """Refuse, before anything is drawn or written, to remake tracked outputs (data/<name> and the figures of the same
    run) from an inventory of another size than the one they were made from (data/inventory_stamps.json). The folded
    inventory holds KIT rows and is never committed, so the committed one on disk is often not theirs. HPD_RESTAMP=1
    replaces them and their stamps."""
    n = len(json.load(open(os.path.join(HERE, "data", "inventory.json"))))
    st = json.load(open(STAMPS))
    bad = [f"{x} (made from {st[x]} searches)" for x in names if st.get(x, n) != n]
    if bad and not os.environ.get("HPD_RESTAMP"):
        sys.exit(f"refusing: data/inventory.json has {n} searches; " + ", ".join(bad) +
                 "; set HPD_RESTAMP=1 to remake them from it")
    st.update({x: n for x in names})
    json.dump(st, open(STAMPS, "w"), indent=1)


def load(record=False):
    inv = json.load(open(os.path.join(HERE, "data", "inventory.json")))
    rows, skipped = [], []
    for x in inv:
        s, lr = setup(x), eff_lr(x)
        why = ("no setting (neither fine-tune nor a process count)" if x["setting"] is None else
               "sigma-only search (no lr)" if "sigonly" in x["sweep"] else
               "best trial read from neither val_loss_no_reg nor the harvest objective"
               if x["best_val_from"] not in ("val_loss_no_reg", "objective") or
               (x["best_val_from"] == "objective" and x["source"] != "hpo_optima.json") else
               f"setup {x['optimizer']}, {x['scheduler']}, {x['loss']} ({x['era']}) not drawn" if s is None else
               "no lr in the best trial" if lr is None else
               "one trial: no search over lr" if (x["n_trials"] or 0) < 2 else
               "no training steps recorded" if not x["t_steps"] else
               "no training-set size recorded" if not x["D_per_proc"] else None)
        if why:
            skipped.append({"sweep": x["sweep"], "setting": x["setting"], "why": why})
            continue
        rows.append(dict(x, setup_label=s, eff=lr, edge=bool(x["lr_at_edge"])))
    if record:  # only lr_figs' own run writes the tracked record; an importer (lr_batch) must not rewrite it
        json.dump(skipped, open(os.path.join(HERE, "data", "excluded.json"), "w"), indent=0)
    return rows


def hd(v):   # half-decade bin
    return round(2 * math.log10(v)) / 2


def medians(rows, key):
    out = defaultdict(list)
    for r in rows:
        if not r["edge"]:
            out[(r["setup_label"], hd(r[key]))].append(r["eff"])
    return {k: (10 ** np.median(np.log10(v)), len(v)) for k, v in out.items() if len(v) >= 3}


def place_legend(fig, axs):
    """The legend of axs[0]'s entries in the first panel whose free corner holds it clear of every point."""
    ps.layout(fig); ps.apply_headroom(fig)
    h, lab = axs[0].get_legend_handles_labels()
    for ncol in (1, 2):
        for ax in axs:
            leg = ps.legend_free(ax, handles=h, labels=lab, ncol=ncol)
            if ps.covered(ax, leg) == 0 and not leg._ps_on_label:
                return
            leg.remove()
    ps.legend_free(axs[0], handles=h, labels=lab, ncol=2 if len(lab) > 6 else 1)
    ps.make_room(axs[0])   # no corner is clear: grow the y range until the legend covers nothing


def draw(rows, key, xlabel, base):
    fig, cells = ps.figure(1, 3)
    for ax, (st, _name) in zip(cells, SETTINGS):
        sub = [r for r in rows if r["setting"] == st]
        med = medians(sub, key)
        for lab, (c, m) in SETUPS.items():
            pts = [r for r in sub if r["setup_label"] == lab]
            for edge in (False, True):
                p = [r for r in pts if r["edge"] == edge]
                if p:
                    ax.scatter([r[key] for r in p], [r["eff"] for r in p], marker=m, alpha=0.5,
                               facecolors="none" if edge else c, edgecolors=c)
            xs = sorted(b for (l, b) in med if l == lab)
            if xs:
                ax.plot([10 ** b for b in xs], [med[(lab, b)][0] for b in xs], color=c)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel({"pretraining": "best lr, pretraining", "scratch": "best lr, from scratch",
                       "fine-tune": r"best lr $\times$ scale, fine-tuned"}[st])
    cell = cells[0]   # the one legend, in the first panel (entries drawn empty there)
    for lab, (c, m) in SETUPS.items():
        cell.scatter([], [], marker=m, color=c, label=lab)
    cell.scatter([], [], marker="o", facecolors="none", edgecolors=ps.C.grey,
                 label="at window edge")
    cell.plot([], [], color=ps.C.grey, label="median")
    place_legend(fig, cells)
    return ps.save(fig, os.path.join(FIGS, base))


def outliers(rows):
    cells = defaultdict(list)
    for r in rows:
        if not r["edge"]:
            cells[(r["setting"], r["setup_label"], hd(r["t_steps"]), hd(r["D_per_proc"]))].append(r)
    out = []
    for k, rs in cells.items():
        if len(rs) < 4:
            continue
        l = np.log10([r["eff"] for r in rs])
        q1, q2, q3 = np.percentile(l, [25, 50, 75])
        spread = max(q3 - q1, 1e-9)
        for r in rs:
            b = band(r) or (r["eff"], r["eff"])
            lo, hi = math.log10(b[0]), math.log10(b[1])
            gap = (lo - q3) if lo > q3 else (q1 - hi) if hi < q1 else 0.0
            if gap >= spread:
                out.append({"sweep": r["sweep"], "process": r["process"], "setting": k[0], "setup": k[1],
                            "t_steps": r["t_steps"], "D_per_proc": r["D_per_proc"], "best_lr": r["eff"],
                            "band": b, "cell_median": 10 ** q2, "cell_iqr": [10 ** q1, 10 ** q3],
                            "cell_n": len(rs), "factor_off": 10 ** (math.log10(r["eff"]) - q2)})
    return sorted(out, key=lambda o: -abs(math.log10(o["factor_off"])))


def main():
    guard("excluded.json", "outliers.json")
    os.makedirs(FIGS, exist_ok=True)
    rows = load(record=True)
    draw(rows, "t_steps", "training steps", "lr_vs_steps")
    draw(rows, "D_per_proc", r"training events per process $D_{\rm train}$", "lr_vs_D")
    out = outliers(rows)
    json.dump({"seed_factor": SEED, "n_searches": len(rows), "outliers": out},
              open(os.path.join(HERE, "data", "outliers.json"), "w"), indent=1)
    from collections import Counter
    print(f"{len(rows)} searches drawn; seed factor {SEED:.3f}; {len(out)} outliers")
    print(Counter((r["setting"], r["setup_label"], r["edge"]) for r in rows))


if __name__ == "__main__":
    main()
