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

SETS = ("17r", "18r", "21", "31", "32")
PAIRS = (("LP", "S"), ("LP", "SP"), ("SP", "S"), ("C", "S"), ("C", "SP"), ("SPw", "S"), ("LPs", "LP"), ("LPmu", "Smu"), ("LPmu", "SPmu"), ("SPmu", "Smu"), ("Cmu", "Smu"), ("Cmu", "SPmu"),
         ("LP", "SPatS"), ("SPatS", "S"), ("C", "SPatS"), ("LP_ttset", "S_ttset"), ("LP_ttset", "SP_ttset"), ("SP_ttset", "S_ttset"), ("LPh", "LP"))
SIZE = {"d3": 1000, "d4": 10000}


def main():
    arms, few = {}, []
    for S in SETS:
        if not os.path.exists(f"{HERE}/data/step{S}_traj.json"):
            continue
        x = {r["run"]: r for r in rows(S)}
        for r in json.load(open(f"{HERE}/data/step{S}_runs.json")):
            v = x.get(r.get("run_dir"))
            if not v or v["last_step"] != r["t_steps"] or not v["best_val_med"]:
                few.append(f"{S} {r['arm']} {r.get('seed')}: no last or selected checkpoint read"); continue
            a, _, d = r["arm"].partition(" ")
            new = S in ("31", "32") and not d
            if S == "32" and r["seed"] > 46:
                continue
            arms.setdefault(("bbx_zz_nlo" if new else "ee_ttbar_nlo", SIZE.get(d, 3162), r["t_steps"]), {}).setdefault(a, {})[r["seed"]] = v
    out, by = [], {}
    for (t, D, T), A in sorted(arms.items()):
        for a, b in (*PAIRS, *((k, "S" + k[2:]) for k in sorted(A) if k.startswith("LP_hp"))):   # and step 32's candidates
            if a not in A or b not in A:
                continue
            if min(len(A[a]), len(A[b])) < 3:
                few.append(f"{t} {D} {T} {a}/{b}: {len(A[a])}, {len(A[b])} seeds"); continue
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
    json.dump({"pairs": out, "by_size": by, "not_counted": few}, open(f"{HERE}/data/s32_select.json", "w"), indent=1)
    for r in out:
        print(r["target"], r["D"], r["T"], r["pair"], *(f"{k[:5]} {r[k]['ratio']:.3g} ({r[k]['s']:.3g}, {r[k]['class']})" for k in ("best_val_med", "final_val_med")), "FLIP" if r["flip"] else "")
    print("\n".join(few))
    print(json.dumps({"by_size": by, "n_not_counted": len(few)}))


if __name__ == "__main__":
    main()
