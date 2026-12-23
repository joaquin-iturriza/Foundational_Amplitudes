"""ft_edge step 32 (d), a count without runs (step32_design.txt): over the runs with trajectories since step 17, does the choice of checkpoint change a comparison, by D_train?
selection_flips.py's classes, unchanged (readout.pair_class: ratio of the arms' geometric means of the validation median against the larger of the seeds' spread and the band at that
D_train), at the checkpoint of lowest validation loss against the last step. A pair flips when its class differs. Pairs of the same runs are counted once; arms below 3 seeds are listed.
    python3 analysis/ft_edge/s32_select.py   -> data/s32_select.json, the counts printed
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import readout as RO  # noqa: E402
from best_vs_final import rows  # noqa: E402
from selection_flips import g  # noqa: E402

SETS = {"17r": "17r", "18r": "18r", "21": "21", "22": "22", "23": "23", "23b": "23", "26": "26", "27": "27", "31": "31", "32": "32"}   # runs file: trajectories file
NAME = {("22", "SPs"): "SP*", ("22", "LPs"): "LP*", ("23b", "SPh"): "H", ("23b", "SPm"): "M", ("32", "LPh"): "LPp"}   # s22b_traj_fig's and s23_fig's names: step 31's LPs is another arm, and step 32's LPh (another parent) is not step 23b's (batch 177)
LEFT = {"22c": "continuations of step 21's runs from step 23320", "24": "continuations of step 21's runs from step 23320", "27c": "continuations of step 21's runs from step 3540"}   # each shares its run's
# training and best checkpoints before the change, and its own selection starts at the change: no comparison of its own
# every comparison of the steps' own readers (s17_read, s18_read, s22b_read, s22b_traj_fig, s23_read, s26_read, s27_read, s31_read, s32_read)
PAIRS = [("LP", "S"), ("LP", "SP"), ("SP", "S"), ("C", "S"), ("C", "SP"), ("LP", "C"), ("SPw", "S"), ("LPs", "LP"), ("LPmu", "Smu"), ("LPmu", "SPmu"), ("SPmu", "Smu"), ("Cmu", "Smu"), ("Cmu", "SPmu"),
         ("LP", "SPatS"), ("SPatS", "S"), ("C", "SPatS"), ("LP_ttset", "S_ttset"), ("LP_ttset", "SP_ttset"), ("SP_ttset", "S_ttset"), ("LPp", "LP")]
PAIRS += [(a, b) for a in ("LPH0", "LPH01") for b in ("LP", "C", "SP", "S")]
PAIRS += [("SP*", "S"), ("LP*", "SP*"), ("LP*", "S"), ("LP*", "LP"), ("SP*", "SP"), ("SP*", "SPatS"), ("SPc", "S"), ("SP*", "SPc"), ("SPc", "SP"), ("LP*", "SPc")]
PAIRS += [(a, b) for a in ("H", "M") for b in ("S", "SP", "SPatS")] + [("LPh", "H"), ("LPh", "S"), ("LPh", "LP")]
PAIRS += [("LP_fill", "SPatS_fill"), ("LP_fill", "LP"), ("SPatS_fill", "SPatS")]
PAIRS += [("LP_head0", "LP"), ("LP_head0", "S"), ("LP_head0", "SPatS_head0"), ("SPatS_head0", "SPatS")]
SIZE = {"d3": 1000, "d4": 10000}


def main():
    arms = {}
    few = [f"step {S}: {why}" for S, why in LEFT.items()]
    for S, tj in SETS.items():
        d = None
        if S == "27":   # its reads are kept by s27_read.py
            d = {k: v["TRJ"] for k, v in json.load(open(f"{HERE}/data/step27_reads.json")).items() if v.get("TRJ")}
        elif not os.path.exists(f"{HERE}/data/step{tj}_traj.json"):
            few.append(f"step {S}: no trajectories yet"); continue
        x = {r["run"]: r for r in rows(tj, d)}
        for r in json.load(open(f"{HERE}/data/step{S}_runs.json")):
            v = x.get(r.get("run_dir"))
            if not v or v["last_step"] != r["t_steps"] or not v["best_val_med"]:
                few.append(f"{S} {r['arm']} {r.get('seed')}: no last or selected checkpoint read"); continue
            if not r.get("rid"):
                continue   # a submission that never became a run: its retry is another row
            a, _, d = r["arm"].partition(" ")
            a = NAME.get((S, a), a)
            new = S in ("31", "32") and not d
            if S == "32" and r["seed"] > 46:
                continue
            arms.setdefault(("bbx_zz_nlo" if new else "ee_ttbar_nlo", SIZE.get(d, 3162), r["t_steps"]), {}).setdefault(a, {})[r["seed"]] = v
    out, by, paired = [], {}, set()
    for (t, D, T), A in sorted(arms.items()):
        for a, b in (*PAIRS, *((k, "S" + k[2:]) for k in sorted(A) if k.startswith("LP_hp"))):   # and step 32's candidates
            if a not in A or b not in A:
                continue
            if min(len(A[a]), len(A[b])) < 3:
                few.append(f"{t} {D} {T} {a}/{b}: {len(A[a])}, {len(A[b])} seeds"); continue
            paired |= {(t, D, T, a), (t, D, T, b)}
            row = {"target": t, "D": D, "T": T, "pair": f"{a}/{b}", "n": [len(A[a]), len(A[b])]}
            for q in ("best_val_med", "final_val_med"):
                va, vb = ([v[q] for v in A[k].values()] for k in (a, b))
                s = max(max(va) / min(va), max(vb) / min(vb))
                row[q] = {"ratio": g(va) / g(vb), "s": s, "class": RO.pair_class(g(va) / g(vb), s, D)}
            row["flip"] = row["best_val_med"]["class"] != row["final_val_med"]["class"]
            row["opposite"] = {row["best_val_med"]["class"], row["final_val_med"]["class"]} == {"A worse", "A better"}
            out.append(row)
            n = by.setdefault(f"{t}_{D}", {"pairs": 0, "flips": 0, "opposite": 0})
            n["pairs"] += 1; n["flips"] += row["flip"]; n["opposite"] += row["opposite"]
    few += [f"{' '.join(map(str, k))} {a}: in no comparison" for k, A in arms.items() for a in A if (*k, a) not in paired]
    json.dump({"pairs": out, "by_size": by, "not_counted": few}, open(f"{HERE}/data/s32_select.json", "w"), indent=1)
    for r in out:
        print(r["target"], r["D"], r["T"], r["pair"], *(f"{k[:5]} {r[k]['ratio']:.3g} ({r[k]['s']:.3g}, {r[k]['class']})" for k in ("best_val_med", "final_val_med")), "FLIP" if r["flip"] else "")
    print("\n".join(few))
    print(json.dumps({"by_size": by, "n_not_counted": len(few)}))


if __name__ == "__main__":
    main()
