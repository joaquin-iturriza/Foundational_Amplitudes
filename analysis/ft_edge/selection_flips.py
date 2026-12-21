"""ft_edge step 16 read (zero cost): does the checkpoint selection on val_loss_no_reg change the fine-tune-against-scratch
comparisons? For every set with trajectories (steps 2, 6, 10, 11, 13r, 14r, 15r) and every design pair A/B of
step2_read.PAIRS present in it, the ratio of the arms' 3-seed geometric means of the validation median |ln(pred/true)|
at the selected checkpoint (best_vs_final.json 'best_val_med', the straight line's alpha = 1 point) and at the final
weights ('final_val_med'), each classed against s = the larger of the two arms' seed spreads (max/min) on the same
quantity, as step2_read classes its pairs: "A worse" (ratio > s), "A better" (ratio < 1/s), "within".
A pair flips when its class differs between the two. Runs without a trajectory or that ended before the last step
(blown) are left out of both and counted.
    python3 analysis/ft_edge/selection_flips.py   -> data/selection_flips.json, a line per pair
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cells  # noqa: E402

PAIRS_SRC = os.path.join(HERE, "step2_read.py")
SETS = ("2", "6", "10", "11", "13r", "14r", "15r")
g = lambda x: float(np.exp(np.mean(np.log(x))))


def pairs():
    """step2_read's PAIRS without importing it (its import reads site logs and the step's run files)"""
    import ast
    ns = {}
    for node in ast.parse(open(PAIRS_SRC).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(x, "id", None) == "PAIRS" for x in node.targets):
            exec(compile(ast.Module([node], []), PAIRS_SRC, "exec"), ns)
    return ns["PAIRS"]


def cls(q, s):
    return "A worse" if q > s else "A better" if q < 1 / s else "within"


def main():
    bvf = json.load(open(os.path.join(HERE, "data", "best_vs_final.json")))
    # beside the design pairs: the batch-385 fine-tune against scratch at the parent's standardization (par:ftedge_weights)
    P = pairs() + (("FatS", "SP", "the fine-tune at scratch's HPs against scratch at the parent's standardization"),
                   ("F", "S", "the fine-tune against scratch, each at its search pick"))
    out, flips, n, seen = {}, [], 0, set()
    for S in SETS:
        if S not in bvf:
            continue
        rows = {r["run"]: r for r in bvf[S]}
        runs = cells.latest(f"step{S}_runs.json", dedup=S != "2")
        by, dropped = {}, 0
        for r in runs:
            x = rows.get(r.get("run_dir"))
            if not x or x["last_step"] is None or not x["best_val_med"]:
                dropped += 1
                continue
            if x["last_step"] != max(r.get("ckpt") or [x["last_step"]]):   # blew up before the end
                dropped += 1
                continue
            by.setdefault((r["target"], r["arm"]), []).append(x)
        for (A, B, what) in P:
            for t in sorted({t for t, _ in by}):
                a, b = by.get((t, A)), by.get((t, B))
                if not a or not b:
                    continue
                key = (t, A, B, tuple(sorted(x["run"] for x in a)), tuple(sorted(x["run"] for x in b)))
                if key in seen:   # the same runs read again in a later set (13r, 14r and 15r share S and SP)
                    continue
                seen.add(key)
                row = {"set": S, "target": t, "pair": f"{A}/{B}", "what": what, "n": [len(a), len(b)]}
                for q in ("best_val_med", "final_val_med"):
                    va, vb = [x[q] for x in a], [x[q] for x in b]
                    s = max(max(va) / min(va), max(vb) / min(vb))
                    row[q] = {"ratio": float("%.3g" % (g(va) / g(vb))), "s": float("%.3g" % s), "class": cls(g(va) / g(vb), s)}
                row["flip"] = row["best_val_med"]["class"] != row["final_val_med"]["class"]
                out.setdefault(S, []).append(row)
                n += 1
                flips += [row] if row["flip"] else []
        out.setdefault(S, [])
        out[f"{S}_dropped"] = dropped
    out["n_pairs"], out["n_flips"] = n, len(flips)
    json.dump(out, open(os.path.join(HERE, "data", "selection_flips.json"), "w"), indent=1)
    for S in SETS:
        for r in out.get(S, []):
            b, f = r["best_val_med"], r["final_val_med"]
            print(S, r["target"], r["pair"], "best %.3g (s %.3g, %s)" % (b["ratio"], b["s"], b["class"]),
                  "final %.3g (s %.3g, %s)" % (f["ratio"], f["s"], f["class"]), "FLIP" if r["flip"] else "")
    print(json.dumps({"n_pairs": n, "n_flips": len(flips), "dropped": {S: out.get(f"{S}_dropped") for S in SETS}}))


if __name__ == "__main__":
    main()
