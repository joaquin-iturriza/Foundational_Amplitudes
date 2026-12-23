"""ft_edge step 27 B: the 15 runs from step 0 were submitted with a --source that is not the run they repeat, so the config_diff stored in their
trajectory.json compares with the wrong run. Retaken here against step 21's run of the same network and, where it exists, the same seed.
    python3 analysis/ft_edge/s27_config.py      data/s27_config.json; exits 1 on a key that no design difference names
"""
import json, os, subprocess, sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OWN = ("run_dir", "run_name", "seed", "training.result_path", "training.save_model_at_steps_dir")   # a run's names, seed and scratch
BASE = {"LP_head0": "LP", "SPatS_head0": "SPatS", "LP": "LP"}
HEAD = 0.02666666666666667   # source: step27_design.txt, B: 1/37.5


def flat(d, p=""):
    return {k: v for a, b in (d or {}).items() for k, v in (flat(b, f"{p}{a}.") if isinstance(b, dict) else {p + str(a): b}).items()}


def main():
    load = lambda f: [r for r in json.load(open(os.path.join(DATA, f))) if r.get("rid")]
    new, old = load("step27_runs.json"), {(r["arm"], r["seed"]): r["run_dir"] for r in load("step21_runs.json")}
    pair = {r["run_dir"]: old.get((BASE[r["arm"]], r["seed"]), old[BASE[r["arm"]], 42]) for r in new}
    p = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--", "; ".join(f"echo; echo 'FT {d}'; cat {d}/config.yaml" for d in sorted({*pair, *pair.values()}))],
                       capture_output=True, text=True, timeout=300, check=True)
    cfg = {b.split("\n", 1)[0].strip(): flat(yaml.safe_load(b.split("\n", 1)[1])) for b in p.stdout.split("\nFT ")[1:]}
    out, bad = {}, 0
    for r in new:
        a, b = cfg[r["run_dir"]], cfg[pair[r["run_dir"]]]
        assert len(a) > 50 and len(b) > 50, (r["run_dir"], len(a), len(b))   # an empty file would compare equal
        d = {k: [b.get(k), a.get(k)] for k in sorted({*a, *b}) if a.get(k) != b.get(k)}
        left = {k: v for k, v in d.items() if k not in OWN}
        head = left.pop("fine_tune.head_lr_scale", None)
        ok = not left and ((head is not None and abs(float(head[1]) - HEAD) < 1e-8) if r["arm"].endswith("head0") else head is None) and a.get("seed", r["seed"]) == r["seed"]
        out[r["run_dir"]] = {"arm": r["arm"], "seed": r["seed"], "against": pair[r["run_dir"]], "diff": d, "unexpected": left, "ok": ok}
        bad += not ok
        print(r["arm"], r["seed"], "ok" if ok else "UNEXPECTED", {**left, "head_lr_scale": head})
    json.dump(out, open(os.path.join(DATA, "s27_config.json"), "w"), indent=1, default=str)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
