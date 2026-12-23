"""ft_edge step 22 Part B figure: every arm trained for 34000 steps on one-loop e+e- -> t t~ (s22b_read.seeds): the
test median |ln r| at the selected checkpoint and the val median at the last step, one row per training setting,
grouped by start and target standardization; geometric mean over seeds, bars the lowest and highest seed; the same for MSE(ln V/B).
    python3 analysis/ft_edge/s22b_fig.py   -> data/s22b_settings{,_mse}_spec.json, figs/ft_edge_s22b_settings{,_mse}.{png,pdf}
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import s22b_read as B  # noqa: E402

# batch and lr of each arm: data/step21_runs.json, data/step22_runs.json (a fine-tune's lr = lr_scale x 0.007817)
hp = lambda b, m, e: rf"batch {b}, lr ${m}\times10^{{{e}}}$"
GROUPS = [(r"from scratch, target's own $\mu$, $\sigma$", [("S", hp(385, 1.8, -3))]),
          (r"from scratch, parent's $\mu$, $\sigma$", [("SP", hp(290, 2.8, -3)), ("SPatS", hp(385, 1.8, -3)),
                                                      ("SPc", hp(290, 1.1, -3)), ("SP*", hp(710, 2.9, -2) + ", searched")]),
          (r"fine-tuned, parent's $\mu$, $\sigma$, fitted head", [("LP", hp(385, 1.8, -3)), ("LP*", hp(710, 2.9, -2))]),
          (r"fine-tuned, parent's $\mu$, $\sigma$, its head", [("C", hp(385, 1.8, -3))])]


def draw(d, keys, name, xlabel, xlim, groups=GROUPS, step="s22b", h=2.0):
    rec, head = [], []
    for g, rows in groups:
        head.append([rows[0][0], g])
        for a, lab in rows:
            for m, k in zip(("test", "val"), keys):
                x = B.gm(d[a][k])
                rec.append({"arm": m, "row": a, "label": lab, "x": x, "xerr": [x - min(d[a][k]), max(d[a][k]) - x]})
    spec = {"kind": "ranked", "order": "given", "out": f"analysis/ft_edge/figs/ft_edge_{step}_{name}", "records": rec,
            "headings": head, "legend": "upper right", "xscale": "log", "xlim": xlim, "legend_pt": "min", "h_mult": h,
            "process": r"$e^{+}e^{-}\to t\bar t$, one loop", "process_loc": "lower right", "xlabel": xlabel,
            "arms": {"test": {"label": "test, lowest-loss checkpoint", "color": "black", "marker": "o"},
                     "val": {"label": "validation, last step", "color": "black", "marker": "o", "open": True}}}
    p = os.path.join(HERE, "data", f"{step}_{name}_spec.json")
    json.dump(spec, open(p, "w"), indent=1)
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "plot.py"), p], check=True)


def main():
    d = B.seeds()
    assert sorted(a for _, r in GROUPS for a, _ in r) == sorted(d)
    draw(d, ("test", "val"), "settings", r"med $|\ln[(V/B)_{\rm pred}/(V/B)_{\rm true}]|$", [1e-6, 1e-3])
    draw(d, ("test_mse", "val_mse"), "settings_mse", r"MSE$(\ln V/B)$", [1e-10, 1e-3])


if __name__ == "__main__":
    main()
