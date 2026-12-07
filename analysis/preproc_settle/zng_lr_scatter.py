#!/usr/bin/env python3
"""Why the q qbar -> Z + n g lr-only searches scatter (Joaquin 2026-12-07: "Please check what's wrong with the z+ng
lr scan"): per finished trial of the eight searches, the selection metric (validation mu-MSE in the standardized
target, the mean of squares) against tail-robust reads of the same checkpoint on the same events, all parsed from the
trial's own log (experiment._metrics_from_arrays, experiment.py:4501-4533):
  mse   = mean (pred - true)^2 in the standardized ln R          ("MSE (prepd)")
  l1    = mean |pred - true| in the standardized ln R           ("L1  (prepd)")
  med   = median |Delta|, Delta = (|M|^2_true - |M|^2_pred)/|M|^2_true, interpolated in log between the logged
          fractions of events with |Delta| < 1e-7 .. 1e-2 ("rate of events in delta interval")
  tail  = mse / l1^2: 1 for |error| all equal, ~1.57 for Gaussian errors, >> 1 when a few events carry the mean
Also the train (2000-event subsample) numbers, the GPU (result json) and site.
Reads sweeps_local/<search>/driver_state.json and the logs mirrored by `site fetch`
(~/.local/share/ccorch/artifacts/FA/<run>/.../out_0.log, the training stage, not sigma_stage).
Writes analysis/preproc_settle/data/zng_lr_scatter.json and prints, per search, the spread (max/min) of each read over
the trials whose lr lies within 3% of each other (groups of >= 2).
    python analysis/preproc_settle/zng_lr_scatter.py
"""
import glob
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ART = os.path.expanduser("~/.local/share/ccorch/artifacts/FA")
SEARCHES = [f"zng{n}_{net}_lr_search" for n in (1, 2, 3) for net in ("lloca", "slim")] + \
           ["zng4_lloca_lr_defaults", "zng4_slim_lr_defaults"]
NUM = r"([0-9.eE+-]+)"


def log_of(rid):
    logs = [p for p in glob.glob(os.path.join(ART, rid, "**", "out_0.log"), recursive=True) if "sigma_stage" not in p]
    return logs[0] if logs else None


def median_delta(rates):
    """|Delta| below which half the events lie, log-interpolated between the logged thresholds."""
    pts = [(1e-8, 0.0)] + rates
    for (t0, r0), (t1, r1) in zip(pts, pts[1:]):
        if r1 >= 0.5:
            f = (0.5 - r0) / (r1 - r0) if r1 > r0 else 1.0
            return 10 ** (math.log10(t0) + f * (math.log10(t1) - math.log10(t0)))
    return float("nan")


def parse(path):
    """First block of final metrics (training stage) per split."""
    out = {}
    for line in open(path, errors="replace"):
        if "Starting experiment" in line and "sigma_stage" in line:
            break
        for key, pat in (("mse", r"MSE \(prepd\) (\w+) \S+: " + NUM), ("l1", r"L1  \(prepd\) (\w+) \S+: " + NUM)):
            m = re.search(pat, line)
            if m:
                out.setdefault(m.group(1), {})[key] = float(m.group(2))
        m = re.search(r"rate of events in delta interval on \S+ (\w+):\s*(\[.*\])", line)
        if m:
            rates = [(float(b), float(a)) for a, b in re.findall(r"'([0-9.]+) \(([0-9.e-]+)\)'", m.group(2))]
            out.setdefault(m.group(1), {})["med"] = median_delta(rates)
    return out


def main():
    res = {}
    for s in SEARCHES:
        trials = json.load(open(os.path.join(ROOT, "sweeps_local", s, "driver_state.json")))["trials"].values()
        gpus = {}
        for f in glob.glob(os.path.join(ROOT, "sweeps_local", s, "results", "*.json")):
            r = json.load(open(f))
            gpus[r["hp_idx"]] = r.get("gpu")
        rows = []
        for t in trials:
            if t["status"] != "observed":
                continue
            path = log_of(t["rid"])
            m = parse(path) if path else {}
            row = {"rid": t["rid"], "site": t["site"], "gpu": gpus.get(t["hp_idx"]), "lr": t["hp"]["training.lr"],
                   "val_loss": t["val_loss"], **{f"{sp}_{k}": v for sp, d in m.items() for k, v in d.items()}}
            if "val_mse" in row and "val_l1" in row:
                row["val_tail"] = row["val_mse"] / row["val_l1"] ** 2
            rows.append(row)
        rows.sort(key=lambda r: r["lr"])
        res[s] = rows
        # groups of near-equal lr (within 3% of the group's first trial)
        groups, cur = [], [rows[0]]
        for r in rows[1:]:
            if r["lr"] <= cur[0]["lr"] * 1.03:
                cur.append(r)
            else:
                groups.append(cur)
                cur = [r]
        groups.append(cur)
        print(f"== {s}")
        for g in groups:
            if len(g) < 2:
                continue
            spread = {k: max(r[k] for r in g) / min(r[k] for r in g)
                      for k in ("val_mse", "val_l1", "val_med", "test_med", "val_tail") if all(k in r for r in g)}
            print(f"  lr {g[0]['lr']:.3e}..{g[-1]['lr']:.3e} ({len(g)} trials): "
                  + " ".join(f"{k} {v:.2f}x" for k, v in spread.items()))
        for r in rows:
            print(f"    lr {r['lr']:.3e} val_mse {r.get('val_mse', float('nan')):.2e} "
                  f"l1 {r.get('val_l1', float('nan')):.2e} med|D| {r.get('val_med', float('nan')):.2e} "
                  f"test med|D| {r.get('test_med', float('nan')):.2e} tail {r.get('val_tail', float('nan')):.0f} "
                  f"{r['gpu']}")
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, "data", "zng_lr_scatter.json"), "w"), indent=1)
    figure(res)


# Per n, the trials of one search whose peak lr agree within 2.5% and that ran on one GPU model (result json "gpu"):
# the validation curves of trials that differ in nothing but a <2.5% lr step.
CASES = [("zng1_slim_lr_search", r"$q\bar q\to Z+1g$, L-GATr slim", ("FA-jeanzay-600e42c4", "FA-jeanzay-bbff8628")),
         ("zng2_lloca_lr_search", r"$q\bar q\to Z+2g$, LLoCa",
          ("FA-jeanzay-e15da5fc", "FA-jeanzay-fa1cba35", "FA-jeanzay-0437ce5f")),
         ("zng3_slim_lr_search", r"$q\bar q\to Z+3g$, L-GATr slim", ("FA-jeanzay-fb503713", "FA-jeanzay-c62c3d1d")),
         ("zng4_lloca_lr_defaults", r"$q\bar q\to Z+4g$, LLoCa",
          ("FA-ccin2p3-f200b31c", "FA-ccin2p3-d53c8bf2", "FA-ccin2p3-2443398d"))]
COLS = ["blue", "vermillion", "green"]


def figure(res):
    """figs/zng_lr_scatter: validation mu-MSE against step, one panel per case of CASES; curves from
    data/kit_curves_zng{123,4}_search.json (tools/kit_curves.py sweep, every 1000 steps)."""
    curves = json.load(open(os.path.join(HERE, "data", "kit_curves_zng123_search.json")))
    curves.update(json.load(open(os.path.join(HERE, "data", "kit_curves_zng4_search.json"))))
    recs, arms, panels = [], {}, []
    for i, (s, label, rids) in enumerate(CASES):
        rows = {r["rid"]: r for r in res[s]}
        gpus = {rows[r]["gpu"] for r in rids}
        assert len(gpus) == 1, (s, gpus)
        lrs = [rows[r]["lr"] for r in rids]
        assert max(lrs) / min(lrs) < 1.025, (s, lrs)
        by_hp = {int(t["file"][2:6]): t for t in curves[s]["trials"]}
        hp_of = {t["rid"]: t["hp_idx"] for t in json.load(open(os.path.join(
            ROOT, "sweeps_local", s, "driver_state.json")))["trials"].values()}
        for j, rid in enumerate(sorted(rids, key=lambda r: rows[r]["lr"])):
            t = by_hp[hp_of[rid]]
            arm = f"{i}_{j}"
            e = int(math.floor(math.log10(rows[rid]["lr"])))
            arms[arm] = {"label": rf"$\eta_{{\max}}={rows[rid]['lr'] / 10 ** e:.3f}\times10^{{{e}}}$",
                         "color": COLS[j], "marker": None, "lw": 1.0}
            recs += [{"panel": i, "arm": arm, "x": x, "y": y} for x, y in zip(t["steps"], t["val"]) if y is not None]
        panels.append({"label": label})
    spec = {"kind": "panels", "out": "analysis/preproc_settle/figs/zng_lr_scatter", "records": recs, "arms": arms,
            "panels": panels, "ncols": 2, "sharey": False, "legend_each": True, "legend": "lower left",
            "panel_loc": "upper right", "yscale": "log", "xlabel": "training step",
            "ylabel": r"$\langle\ln^2(|\mathcal{M}|^2_{\rm pred}/|\mathcal{M}|^2_{\rm true})\rangle/\sigma^2_{\ln R}$"}
    path = os.path.join(HERE, "data", "zng_lr_scatter.spec.json")
    json.dump(spec, open(path, "w"), indent=1)
    os.system(f"{sys.executable} {os.path.join(ROOT, 'tools', 'plot.py')} {path}")


if __name__ == "__main__":
    main()
