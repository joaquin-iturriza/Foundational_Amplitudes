#!/usr/bin/env python3
"""q qbar -> Z + n g, n = 1..4, the lr-only searches of LLoCa and L-GATr slim (D771 at n = 1..3, D747 at n = 4):
validation mu-MSE at each finished trial's best checkpoint against its training.lr, both networks per n, with each
search's lr window [c/10, 10c] (D792) (Joaquin 2026-12-04: "Can you send me the plots for the lr optimization, training curves
and a preliminary version of the final figure for z+ng?").

Reads sweeps_local/<search>/driver_state.json (status, hp, val_loss = the trial's best-checkpoint val mu-MSE, the
heterosc_select mu_mse objective) and each config's search_space; prints every trial, the failed and unfinished ones
apart; writes data/zng_lr_search.plot.json for tools/plot.py.
    python analysis/preproc_settle/zng_lr_search_fig.py
    python tools/plot.py analysis/preproc_settle/data/zng_lr_search.plot.json"""
import json
import os

import yaml

YL = r"$\langle(\ln|\mathcal{M}|^2_{\rm pred}-\ln|\mathcal{M}|^2_{\rm true})^2\rangle/\sigma^2_{\ln R}$"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NET = {"lloca": ("LLoCa", "vermillion", "o"), "slim": ("L-GATr slim", "blue", "s")}


def search(n, net):
    return f"zng{n}_{net}_lr_search" if n < 4 else f"zng4_{net}_lr_defaults"


def main():
    recs, rows, wins = [], {}, {}
    for n in (1, 2, 3, 4):
        for net in NET:
            s = search(n, net)
            st = json.load(open(os.path.join(ROOT, "sweeps_local", s, "driver_state.json")))["trials"]
            cfg = yaml.safe_load(open(os.path.join(ROOT, "sweep", f"sweep_config_{s}.yaml")))
            sp = [p for p in cfg["search_space"] if p["name"] == "training.lr"][0]
            wins[(n, net)] = (sp["low"], sp["high"])
            rows[s] = []
            for k, t in sorted(st.items(), key=lambda x: int(x[0])):
                lr, v = t["hp"]["training.lr"], t.get("val_loss")
                rows[s].append((int(k), t["status"], lr, v, t["rid"]))
                if t["status"] == "observed" and v is not None:
                    recs.append({"panel": n - 1, "arm": net, "x": lr, "y": v})
    for s, r in rows.items():
        obs = [x for x in r if x[1] == "observed"]
        print(f"{s}: {len(obs)} observed of 16; " + "; ".join(
            f"trial {i} {st} lr {lr:.3g} val {v if v is None else f'{v:.3g}'} ({rid})" for i, st, lr, v, rid in r))
    ys = [d["y"] for d in recs]
    for (n, net), (lo, hi) in wins.items():   # each window a bar over the points, one height per network
        y = max(d["y"] for d in recs if d["panel"] == n - 1 and not d["arm"].startswith("win_")) * (4 if net == "lloca" else 12)
        recs += [{"panel": n - 1, "arm": "win_" + net, "x": lo, "y": y}, {"panel": n - 1, "arm": "win_" + net, "x": hi, "y": y}]
    arms = {net: {"label": lab, "color": c, "marker": m, "line": ""} for net, (lab, c, m) in NET.items()}
    arms.update({"win_" + net: {"label": r"$[c/10,\,10c]$, " + lab, "color": c, "marker": "|", "line": "-", "lw": 2}
                 for net, (lab, c, m) in NET.items()})
    spec = {"kind": "panels", "out": "analysis/preproc_settle/figs/zng_lr_search",
            "panels": [{"label": rf"$q\bar q\to Z+{n}g$", "xticks": [1e-3, 3e-3, 1e-2], **({"ylabel": YL} if n in (1, 3) else {})} for n in (1, 2, 3, 4)], "panel_loc": "upper right",
            "legend": "lower left", "legend_panel": 1, "ncol": 1, "sharey": False, "ncols": 2,
            "xlabel": r"$\eta_{\max}$", "ylabel": YL,
            "xscale": "log", "yscale": "log", "records": recs, "arms": arms}
    json.dump(spec, open(os.path.join(HERE, "data", "zng_lr_search.plot.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(HERE, "data", "zng_lr_search.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
