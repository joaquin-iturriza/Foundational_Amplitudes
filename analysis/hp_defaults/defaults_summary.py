"""The numbers of docs/results.tex sec:hpdefaults, read from the hp_defaults outputs (lr_rules.json from lr_batch.py,
lr_cells.json and other_hps.json from summary_figs.py, sensitivity.json, pairs.json, batch_choice.json from
batch_choice.py, gitignored under D808). Prints one JSON object (tools/verify_claims.py).
    python3 analysis/hp_defaults/defaults_summary.py"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from sweep.lr_law import LAWS, lr_centre  # noqa: E402

MUON = "Muon, cosine, het. loss"   # the default setup (D685)


def g3(x):
    return float("%.3g" % x)


def load(name):
    return json.load(open(os.path.join(HERE, "data", name)))


def main():
    out = {}
    cells = load("lr_cells.json")
    out["n_searches"] = sum(c["n"] for c in cells)
    for st in ("scratch", "fine-tune"):
        cs = [c for c in cells if c["setting"] == st and c["setup"] == MUON]
        big = [c["median_lr"] for c in cs if c["n"] >= 10 and c["median_lr"]]
        out[f"cells.{st}"] = {"n_cells": len(cs), "n": sum(c["n"] for c in cs), "n_big": len(big),
                              "big_lo": g3(min(big)), "big_hi": g3(max(big))}
    big_pre = [c for c in cells if c["setting"] == "pretraining" and c["n"] >= 10 and c["log10_steps"] == 5.0]
    out["cells.pretraining_1e5"] = {"n": big_pre[0]["n"], "lr": g3(big_pre[0]["median_lr"])}

    rules = load("lr_rules.json")
    pre = next(r for r in rules["rules"] if r["setting"] == "pretraining")
    k = LAWS["pretraining"]
    out["law.pretraining"] = {"A": round(10 ** k["const"], 3), "alpha": round(-k["t"], 3), "n": pre["n"],
                              "lr_1e3": g3(pre["lr_at"]["1000.0"]), "lr_1e5": g3(pre["lr_at"]["100000.0"])}
    for st in ("scratch", "fine-tune"):   # the window centre c the text writes out, and c at 1000 steps, D = 1000, 1 process
        k = LAWS[st]
        out[f"law.{st}"] = {"const": k["const"], "t": k["t"], "t2": k["t2"], "D": k["D"], "B": k["B"],
                            "c_1e3": g3(lr_centre(st, 1000, d_train=1000, n_processes=1))}
    out["muon_factor"] = {st: LAWS[st]["muon"] for st in ("scratch", "fine-tune")}
    out["muon_factor_n"] = {st: rules["muon_on_adamw_law"]["summary"][st]["n"] for st in ("scratch", "fine-tune")}
    ld = rules["layer_decay"]["AdamW"]["bins"]   # [centre, median loss, trials, ...] per layer-decay bin
    best = min(ld, key=lambda b: b[1])
    worst = max(ld, key=lambda b: b[1])   # bins are 0.05 wide (lr_batch.layer_decay)
    out["layer_decay"] = {"best_lo": round(best[0] - 0.025, 2), "best_hi": round(best[0] + 0.025, 2),
                          "best_loss": round(best[1], 2), "worst_lo": round(worst[0] - 0.025, 2),
                          "worst_hi": round(worst[0] + 0.025, 2), "worst_loss": round(worst[1], 2),
                          "n_trials": sum(b[2] for b in ld)}

    oth = {(o["hp"], o["setting"]): o for o in load("other_hps.json") if o["setup"] == MUON}
    for hp in ("warmup_frac", "reg_lambda", "muon_wd"):
        for st in ("scratch", "fine-tune"):
            o = oth[(hp, st)]
            out[f"other.{hp}.{st}"] = {"median": float("%.2g" % o["median"]), "n": o["n"]}
    out["other.lr_scale"] = {"median": round(oth[("lr_scale", "fine-tune")]["median"], 2),
                             "n": oth[("lr_scale", "fine-tune")]["n"]}
    out["other.ema_on"] = {st: round(oth[("ema_on", st)]["share_on"], 2) for st in ("scratch", "fine-tune")}

    s = load("sensitivity.json")["summary"]
    out["sens.n"] = {st: s[f"{st} | lr"]["n_searches"] for st in ("pretraining", "scratch", "fine-tune")}
    out["sens.lr"] = {st: round(s[f"{st} | lr"]["spread_median"], 2) for st in ("pretraining", "scratch", "fine-tune")}
    out["sens.lr_scale"] = round(s["fine-tune | fine-tune lr scale"]["spread_median"], 2)
    out["sens.layer_decay"] = {"spread": round(s["fine-tune | layer-wise lr decay"]["spread_median"], 2),
                               "n": s["fine-tune | layer-wise lr decay"]["n_searches"]}
    rest = [v["spread_median"] for kk, v in s.items()
            if kk.split(" | ")[1] not in ("lr", "fine-tune lr scale", "layer-wise lr decay")]
    out["sens.rest"] = {"lo": round(min(rest), 2), "hi": round(max(rest), 2)}
    out["sens.ema"] = {st: round(s[f"{st} | EMA on or off"]["spread_median"], 2)
                       for st in ("pretraining", "scratch", "fine-tune")}
    out["sens.n_tests"] = len(s)
    out["sens.holm"] = sorted(kk for kk, v in s.items() if v["moves_loss_holm"])
    out["seed_factor"] = round(load("sensitivity.json")["seed_factor"], 3)

    r = load("pairs.json")["lnmed"]["ratio"]
    for key, name in (("Muon_68224 over AdamW_68224", "muon"), ("WSD over cosine", "wsd")):
        for cl in ("PP4", "EE4"):
            x = r[key][cl]
            out[f"pair.{name}.{cl}"] = {"R": round(x["R"], 3), "lo": round(x["widened"][0], 3),
                                        "hi": round(x["widened"][1], 3)}

    try:   # gitignored (D808): present only where batch_choice.py ran
        b = load("batch_choice.json")["summary"]["by_setting"]
        out["batch"] = {st: {"n": b[st]["n"], "won": b[st]["smallest_wins_vs_null"]["observed"],
                             "expected": round(b[st]["smallest_wins_vs_null"]["expected"], 1)} for st in b}
    except FileNotFoundError:
        out["batch"] = None
    print(json.dumps(out))


if __name__ == "__main__":
    main()
