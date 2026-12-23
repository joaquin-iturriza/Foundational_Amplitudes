"""ft_edge step 23 (step23_design.txt, "Reruns", "Gate"): from the search's ended trials, H (lowest val_loss_no_reg) and M (lowest
val median at its selected checkpoint, if not H), and which of them the gate stops. After `readout.py collect s23srch`.
    python3 analysis/ft_edge/s23_gate.py   -> data/s23_gate.json, read by submit_step2.py --picks s23
"""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = "ftedge_s23_spsrchmid34k_ee_ttbar_nlo"
GATE, BEST_MIN = 2.5, 0.95 * 34000   # source: the design (2.5x SP's seed-42 val median; no gate on a checkpoint before 0.95 T)

EDGE = 128 * (3162 / 128) ** 0.05   # 150: within 5% of the batch window's lower log edge the window is extended once (the design's Cases)


def must_extend(H, n_trials):
    """H at the batch window's lower edge while the search has its first 8 trials: 3 more before any rerun, once"""
    return n_trials == 8 and H["hp"]["training.batchsize"] <= EDGE


def pick(rows, sp42):
    """rows: {trial, hp, loss, val_med, best_step} per observed trial; sp42: SP's val median at seed 42, the same read"""
    H, M = min(rows, key=lambda r: r["loss"]), min(rows, key=lambda r: r["val_med"])
    out = {"sp42_val_med": sp42, "rows": rows}
    for n, r in (("H", H), ("M", M if M is not H else None)):
        out[n] = r and {**r, "over_sp42": r["val_med"] / sp42, "gate_applies": r["best_step"] >= BEST_MIN,
                        "gated": bool(r["best_step"] >= BEST_MIN and r["val_med"] > GATE * sp42)}
    return out


def main():
    import readout as RO
    tr = json.load(open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "sweeps_local", SEARCH, "driver_state.json")))["trials"]
    tr = list(tr.values() if isinstance(tr, dict) else tr)
    assert len(tr) in (8, 11) and all(v.get("status") in ("observed", "failed") for v in tr), "the search has not ended (8 trials, 11 once extended)"
    code = ("import glob,json,re;print('BEST '+json.dumps({int(re.search(r'/hp([0-9]+)_t',f).group(1)):json.load(open(f))['best_step'] "
            f"for f in sorted(glob.glob('sweeps/{SEARCH}/results/hp*_t34000_*.json'))}}))")
    o = subprocess.run(["site", "run", "ccin2p3", "FA", "--item", "ft_edge", "--quote", "--", "python3", "-c", code], capture_output=True, text=True, timeout=300)
    best = {int(k): v for k, v in json.loads(next(x for x in o.stdout.splitlines() if x.startswith("BEST "))[5:]).items()}
    med = lambda s, m: (lambda v: float(np.median(np.abs(next(x["r"] for k, x in v.items() if m(k)).astype(float)))))(RO.load(s, "val")[1])
    rows = [{"trial": v["hp_idx"], "hp": v["hp"], "loss": v["val_loss"], "best_step": best[v["hp_idx"]],
             "val_med": med("s23srch", lambda k: f"_t{v['hp_idx']}|" in k)} for v in tr if v["status"] == "observed"]
    out = pick(rows, med("s21", lambda k: "|SP_t" in k and k.endswith("|s42")))
    assert not must_extend(out["H"], len(tr)), f"H {out['H']['hp']} is at the batch window's lower edge: extend it by half a decade, 3 trials, first (step23_design.txt, Cases)"
    out["failed"] = [{"trial": v["hp_idx"], "cause": v.get("cause")} for v in tr if v["status"] == "failed"]   # listed apart, never rerun
    json.dump(out, open(os.path.join(HERE, "data", "s23_gate.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    if sys.argv[1:] == ["--self-test"]:
        R = lambda t, l, m, b=34000: {"trial": t, "hp": {}, "loss": l, "val_med": m, "best_step": b}
        p = pick([R(1, 1., 3e-5), R(2, 2., 1e-5), R(3, 3., 2e-5)], 1e-5)
        assert (p["H"]["trial"], p["H"]["gated"], p["M"]["trial"], p["M"]["gated"]) == (1, True, 2, False)
        assert not pick([R(1, 1., 3e-5, 20000)], 1e-5)["H"]["gated"] and pick([R(1, 1., 3e-5)], 1e-5)["M"] is None
        e = lambda b, n: must_extend({"hp": {"training.batchsize": b}}, n)
        assert e(140, 8) and not e(140, 11) and not e(160, 8)
    else:
        main()
